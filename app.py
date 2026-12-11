"""Streamlit Web Dashboard for GPS Spoofing Detection and Response System."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gps_spoofing.config import AppConfig, configure_logging, load_config  # noqa: E402
from gps_spoofing.data_input import (  # noqa: E402
    DATA_SOURCE_BENCHMARK,
    DATA_SOURCE_REAL,
    DATA_SOURCE_SYNTHETIC,
    LoadedAISDataset,
    generate_synthetic_demo_ais,
    load_ais_csv,
)
from gps_spoofing.detector import (  # noqa: E402
    GRUDetector,
    ModelLoadError,
    TensorFlowRuntimeError,
    check_tensorflow_runtime,
    discover_model_path,
)
from gps_spoofing.geo import (  # noqa: E402
    build_global_ship_folium_map,
    google_maps_url,
    summarize_global_vessel_locations,
)
from gps_spoofing.notifier import (  # noqa: E402
    AppsScriptNotifier,
    GmailSMTPNotifier,
    build_unconditional_ships_report,
    gmail_compose_url,
    normalize_recipients,
)
from gps_spoofing.pipeline import DetectionPipeline, PipelineResult  # noqa: E402
from gps_spoofing.preprocessing import FEATURE_COLUMNS, ScalerWrapper  # noqa: E402
from gps_spoofing.response import ResponseModule  # noqa: E402
from gps_spoofing.validation import AISValidationError  # noqa: E402


def _simulated_heuristic_scorer(sequences: np.ndarray) -> np.ndarray:
    """Explicitly labeled non-ML kinematic heuristic ONLY for UI/Response testing
    when the TensorFlow GRU runtime or .h5 artifact is unavailable.
    """
    # Feature indices in FEATURE_COLUMNS: 5=speed_calc, 6=acceleration, 7=delta_heading, 13=prediction_error
    speed_mag = np.max(np.abs(sequences[:, :, 5]), axis=1)
    accel_mag = np.max(np.abs(sequences[:, :, 6]), axis=1)
    heading_mag = np.max(np.abs(sequences[:, :, 7]), axis=1)
    pred_err_mag = np.max(np.abs(sequences[:, :, 13]), axis=1)

    raw_score = (
        0.03 * speed_mag
        + 0.08 * accel_mag
        + 0.005 * heading_mag
        + 0.0005 * pred_err_mag
    )
    probs = 1.0 / (1.0 + np.exp(-(raw_score - 1.5)))
    return np.clip(probs, 0.0, 1.0)


def _init_page() -> None:
    st.set_page_config(
        page_title="GPS Spoofing Detection & Response Platform",
        page_icon="🛰️",
        layout="wide",
    )
    st.title("🛰️ GPS Spoofing Detection & Response Platform (MASS)")
    st.caption(
        "AIS Validation → 21-Feature Preprocessing → 10-Step Vessel Sequences → "
        "GRU Spoofing Detection → Stateful Confirmation & Alerting"
    )


@st.cache_resource(show_spinner="Checking TensorFlow runtime...")
def _get_cached_tf_status():
    return check_tensorflow_runtime()


def _render_runtime_sidebar(config: AppConfig) -> tuple[float, int, int, bool, bool]:
    st.sidebar.header("⚙️ System & Runtime Diagnostics")

    if st.sidebar.button("🔍 Test TensorFlow Runtime", use_container_width=True):
        with st.sidebar:
            st.session_state["tf_status"] = _get_cached_tf_status()

    tf_status = st.session_state.get("tf_status")
    if tf_status is None:
        st.sidebar.info(
            "TensorFlow probe deferred for fast startup. Click **🔍 Test TensorFlow Runtime** "
            "or run real GRU inference to verify native TensorFlow DLL loading."
        )
    elif tf_status.available:
        st.sidebar.success(f"TensorFlow {tf_status.tf_version} ready")
    elif tf_status.blocked_by_app_control:
        st.sidebar.error(
            "TensorFlow DLL blocked by Windows Smart App Control (WinError 4551). "
            "Run in WSL2 Ubuntu (`scripts/setup_wsl.sh`) or Google Colab for native TF."
        )
    else:
        st.sidebar.error(f"TensorFlow unavailable: {tf_status.error_type}")

    try:
        model_path = discover_model_path(config.model_path, config.project_root)
        st.sidebar.success(f"GRU Model found: `{model_path.name}`")
        model_available = True
    except ModelLoadError:
        st.sidebar.warning(
            "Missing `gru_spoofing_detector.h5`. Place it under `models/gru_spoofing_detector.h5`."
        )
        model_available = False

    if config.scaler_path.is_file():
        st.sidebar.success(f"Scaler found: `{config.scaler_path.name}`")
    else:
        st.sidebar.info("No saved `scaler.joblib` found (sequences will use unscaled features).")

    if config.apps_script_webhook_url:
        st.sidebar.success("Email Webhook: Configured via env var")
    else:
        st.sidebar.info("Email Webhook: Not configured (safe dry-log mode)")

    st.sidebar.divider()
    st.sidebar.header("🎛️ Alert & Pipeline Controls")
    threshold = st.sidebar.slider(
        "Spoofing Probability Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(config.spoofing_threshold),
        step=0.05,
    )
    confirmation_required = st.sidebar.number_input(
        "Consecutive Detections to Confirm",
        min_value=1,
        max_value=10,
        value=int(config.confirmation_required),
        step=1,
    )
    cooldown_seconds = st.sidebar.number_input(
        "Alert Cooldown (seconds)",
        min_value=0,
        max_value=3600,
        value=int(config.alert_cooldown_seconds),
        step=30,
    )
    pad_short_vessels = st.sidebar.checkbox(
        "Pad vessels with < 10 observations",
        value=False,
        help="Pads short tracks with their earliest observation so single-point AIS snapshots can form 10-step windows.",
    )

    can_run_real_gru = bool(tf_status and tf_status.available and model_available)
    use_mock_demo = st.sidebar.checkbox(
        "Use Simulated Heuristic Scorer (UI/Response Demo Only)",
        value=not can_run_real_gru,
        help="Never represents trained GRU accuracy. Only for testing preprocessing, confirmation, CSV logging, and UI when TF/.h5 is unavailable.",
    )
    return threshold, int(confirmation_required), int(cooldown_seconds), pad_short_vessels, use_mock_demo


def _select_dataset(config: AppConfig) -> LoadedAISDataset | None:
    st.subheader("1. AIS Data Input")
    input_mode = st.radio(
        "Select AIS Input Source",
        options=[
            "Upload AIS CSV File (Real AIS)",
            "Project Benchmark Dataset (Data/gps_spoofing data.csv)",
            "Project Original AIS Sample (Data/AIS (original dataset).csv)",
            "Generate Synthetic Demonstration Tracks (Simulated)",
        ],
        horizontal=True,
    )

    if input_mode == "Upload AIS CSV File (Real AIS)":
        uploaded = st.file_uploader("Upload CSV with MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading", type=["csv"])
        if uploaded is not None:
            return load_ais_csv(uploaded, data_source=DATA_SOURCE_REAL, source_name=uploaded.name)
        return None

    if input_mode == "Project Benchmark Dataset (Data/gps_spoofing data.csv)":
        path = config.project_root / "Data" / "gps_spoofing data.csv"
        if path.is_file():
            st.info(f"Loaded benchmark file `{path.name}` (contains labeled Normal and simulated Spoofed points).")
            return load_ais_csv(path, data_source=DATA_SOURCE_BENCHMARK)
        st.error(f"Dataset not found at {path}")
        return None

    if input_mode == "Project Original AIS Sample (Data/AIS (original dataset).csv)":
        path = config.project_root / "Data" / "AIS (original dataset).csv"
        if path.is_file():
            st.info(f"Loaded real NOAA AIS sample `{path.name}`.")
            return load_ais_csv(path, data_source=DATA_SOURCE_REAL)
        st.error(f"Dataset not found at {path}")
        return None

    st.warning(
        "⚠️ **Synthetic Demonstration Mode**: Generated vessel tracks are artificial test data "
        "and are strictly labeled `synthetic_demo` — never real vessel observations."
    )
    col1, col2, col3 = st.columns(3)
    normal_n = col1.number_input("Normal Demo Vessels", min_value=1, max_value=10, value=2)
    spoof_n = col2.number_input("Spoofed Demo Vessels", min_value=0, max_value=10, value=2)
    steps_n = col3.number_input("Points per Vessel", min_value=10, max_value=50, value=15)
    return generate_synthetic_demo_ais(
        num_normal_vessels=int(normal_n),
        num_spoofed_vessels=int(spoof_n),
        steps_per_vessel=int(steps_n),
    )


def _render_head_gmail_panel(result: PipelineResult, config: AppConfig) -> None:
    st.markdown("### 📧 Gmail Notification (Two Recipients + Editable Message)")
    st.caption(
        "Enter two `@gmail.com` addresses, edit or write your message below "
        "(pre-filled with all flagged/unconditional ships and their Google Maps locations), "
        "and either open directly in Gmail Web or send via Gmail SMTP."
    )

    col_r1, col_r2 = st.columns(2)
    email_1 = col_r1.text_input(
        "Gmail Recipient 1 (Main Head)",
        value=config.head_notification_email or "",
        placeholder="first.head@gmail.com",
        key="head_gmail_recipient_1",
    )
    email_2 = col_r2.text_input(
        "Gmail Recipient 2 (Co-Head / Operations)",
        value=config.secondary_notification_email or "",
        placeholder="second.head@gmail.com",
        key="head_gmail_recipient_2",
    )

    recipients = normalize_recipients([email_1, email_2])

    include_all = st.checkbox(
        "Include all evaluated ships alongside flagged/unconditional ships",
        value=True,
        key="head_gmail_include_all",
    )

    report = build_unconditional_ships_report(
        result.predictions_df,
        recipient=recipients or ["recipient1@gmail.com"],
        data_source=result.data_source,
        inference_mode=result.inference_mode,
        include_all_ships=include_all,
    )

    c_m1, c_m2, c_m3 = st.columns(3)
    c_m1.metric("Flagged / Unconditional Ships", report.flagged_ships_count)
    c_m2.metric("Total Ships in Report", len(report.ships_df))
    c_m3.metric("Recipients Entered", len(recipients))

    # Editable subject and message body (writing enabled)
    dataset_sig = f"{result.source_name}_{len(result.predictions_df)}_{include_all}"
    if st.session_state.get("email_draft_sig") != dataset_sig:
        st.session_state["email_draft_sig"] = dataset_sig
        st.session_state["editable_email_subject"] = report.subject
        st.session_state["editable_email_body"] = report.text_body

    edited_subject = st.text_input(
        "Email Subject (editable)",
        key="editable_email_subject",
    )
    edited_body = st.text_area(
        "Email Message (writing enabled — edit or add notes freely)",
        height=240,
        key="editable_email_body",
    )

    valid_recipients = [addr for addr in recipients if "@" in addr]

    st.markdown("#### Send Options")
    c_opt1, c_opt2 = st.columns(2)

    with c_opt1:
        st.markdown("**Option 1: One-Click Open in Gmail Web (Recommended)**")
        st.caption("Opens your logged-in Gmail compose window with both recipients, subject, and message pre-filled.")
        if valid_recipients:
            compose_link = gmail_compose_url(
                valid_recipients,
                subject=edited_subject,
                body=edited_body,
            )
            st.link_button(
                "✉️ Open & Send in Gmail (Browser)",
                url=compose_link,
                type="primary",
                use_container_width=True,
            )
        else:
            st.info("Enter at least one valid `@gmail.com` address above to enable the Gmail compose button.")

    with c_opt2:
        st.markdown("**Option 2: Direct Send via Gmail SMTP**")
        col_s1, col_s2 = st.columns(2)
        smtp_sender = (
            col_s1.text_input(
                "Sender Gmail Address",
                value=config.gmail_sender_email or "",
                placeholder="sender@gmail.com",
                key="head_smtp_sender",
            ).strip()
            or None
        )
        smtp_pass = (
            col_s2.text_input(
                "Gmail App Password (16-char)",
                value=config.gmail_app_password or "",
                type="password",
                key="head_smtp_pass",
            ).strip()
            or None
        )
        if st.button("📨 Send Directly via Gmail SMTP", key="send_head_gmail_btn", use_container_width=True):
            if not valid_recipients:
                st.error("Please enter at least one valid `@gmail.com` recipient address above.")
                return
            smtp_notifier = GmailSMTPNotifier(
                sender_email=smtp_sender,
                app_password=smtp_pass,
                timeout_seconds=config.request_timeout_seconds,
            )
            res = smtp_notifier.send_digest(
                report,
                custom_subject=edited_subject,
                custom_text_body=edited_body,
            )
            if res.sent:
                st.success(
                    f"Email sent to `{', '.join(valid_recipients)}` "
                    f"(status={res.status_code}, attempts={res.attempts})."
                )
            else:
                st.error(
                    f"Gmail SMTP send failed: {res.error} "
                    f"(status={res.status_code}, attempts={res.attempts}). "
                    "You can use Option 1 (Open & Send in Gmail) immediately without an App Password."
                )


def _render_results(result: PipelineResult, config: AppConfig) -> None:
    if result.inference_mode != "GRU_TENSORFLOW_INFERENCE":
        st.warning(
            "🧪 **Simulated Heuristic Scorer Active**: Probabilities below were produced by a "
            "non-ML test heuristic because TensorFlow runtime or `gru_spoofing_detector.h5` is unavailable."
        )
    if result.is_synthetic:
        st.info("ℹ️ Dataset Provenance: **SYNTHETIC DEMONSTRATION DATA** (`synthetic_demo`)")
    else:
        st.success(f"✅ Dataset Provenance: **{result.data_source}** (`{result.source_name}`)")

    for warn in result.warnings:
        st.warning(warn)

    df = result.predictions_df
    confirmed_df = df[df["Action"].isin(["CONFIRMED", "CONFIRMED_DEDUPLICATED"])]
    pending_df = df[df["Action"] == "PENDING"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Valid AIS Rows", result.validation_report.valid_rows)
    m2.metric("Unique Vessels", result.validation_report.unique_vessels)
    m3.metric("Evaluated Sequences", len(df))
    m4.metric("Pending Alerts", len(pending_df))
    m5.metric("Confirmed Alerts", len(confirmed_df))

    tab_map, tab_vessels, tab_alerts, tab_gmail = st.tabs(
        [
            "🗺️ Global Ship Map & Google Location",
            "📊 Vessel Predictions",
            "🚨 Pending & Confirmed Alerts",
            "📧 Gmail Notifications",
        ]
    )

    with tab_map:
        vessel_summary_df = summarize_global_vessel_locations(df)
        vessel_options = ["All Vessels (Global View)"] + vessel_summary_df["Vessel_ID"].tolist()
        selected_option = st.selectbox(
            "Focus on Global Ship Location",
            options=vessel_options,
            index=0,
        )
        selected_vid = (
            None if selected_option == "All Vessels (Global View)" else selected_option
        )

        if selected_vid is not None:
            row = vessel_summary_df[vessel_summary_df["Vessel_ID"] == selected_vid].iloc[0]
            c_info, c_btn = st.columns([3, 1])
            c_info.info(
                f"📍 **{selected_vid}** — Global Coordinates: `{row['Latitude']:.6f}, {row['Longitude']:.6f}` "
                f"({row['Coordinates_DMS']}) | Status: **{row['Latest_Action']}** | "
                f"Max Prob: **{row['Max_Spoofing_Prob']:.3f}**"
            )
            c_btn.link_button(
                "🌐 Open in Google Maps",
                url=str(row["Google_Maps"]),
                use_container_width=True,
            )

        folium_map = build_global_ship_folium_map(df, selected_vessel_id=selected_vid)
        components.html(folium_map._repr_html_(), height=520, scrolling=False)

        st.markdown("#### 🌍 Global Ship Locations & Google Maps Directory")
        st.dataframe(
            vessel_summary_df,
            use_container_width=True,
            column_config={
                "Google_Maps": st.column_config.LinkColumn(
                    "Google Maps",
                    display_text="Open in Google Maps",
                ),
                "Max_Spoofing_Prob": st.column_config.NumberColumn(
                    "Max Spoofing Prob",
                    format="%.3f",
                ),
            },
        )

    with tab_vessels:
        display_df = df.copy()
        display_df["Google_Maps"] = [
            google_maps_url(lat, lon)
            for lat, lon in zip(display_df["Latitude"], display_df["Longitude"])
        ]
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "Google_Maps": st.column_config.LinkColumn(
                    "Google Maps",
                    display_text="Open Location",
                ),
            },
        )
        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Detection Results (CSV)",
            data=csv_bytes,
            file_name="detection_results.csv",
            mime="text/csv",
        )

    with tab_alerts:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Pending Alerts**")
            if pending_df.empty:
                st.info("No pending alerts in this run.")
            else:
                st.dataframe(pending_df, use_container_width=True)
        with c2:
            st.markdown("**Confirmed Alerts**")
            if confirmed_df.empty:
                st.info("No confirmed spoofing alerts in this run.")
            else:
                st.dataframe(confirmed_df, use_container_width=True)

    with tab_gmail:
        _render_head_gmail_panel(result, config)


def _render_alert_history(config: AppConfig) -> None:
    st.divider()
    st.subheader("3. Alert History Log")
    if config.alerts_csv_path.is_file():
        history_df = pd.read_csv(config.alerts_csv_path)
        st.caption(f"Persisted CSV log: `{config.alerts_csv_path}` ({len(history_df)} records)")
        display_hist = history_df.tail(200).copy()
        if {"Latitude", "Longitude"}.issubset(display_hist.columns) and not display_hist.empty:
            display_hist["Google_Maps"] = [
                google_maps_url(lat, lon)
                for lat, lon in zip(display_hist["Latitude"], display_hist["Longitude"])
            ]
        st.dataframe(
            display_hist,
            use_container_width=True,
            column_config={
                "Google_Maps": st.column_config.LinkColumn(
                    "Google Maps",
                    display_text="Open Location",
                ),
            },
        )
        st.download_button(
            "⬇️ Export Alert History (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="spoofing_alerts_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No alert history logged yet. Run detection above to populate `outputs/spoofing_alerts.csv`.")


def main() -> None:
    _init_page()
    config = load_config(PROJECT_ROOT)
    configure_logging(config)

    threshold, confirmation_required, cooldown_seconds, pad_short, use_mock_demo = (
        _render_runtime_sidebar(config)
    )

    dataset = _select_dataset(config)
    if dataset is not None:
        with st.expander("Preview Raw Input (first 20 rows)", expanded=False):
            st.dataframe(dataset.dataframe.head(20), use_container_width=True)

        st.subheader("2. Run Spoofing Detection")
        if st.button("🚀 Run Detection Pipeline", type="primary"):
            try:
                notifier = AppsScriptNotifier(
                    webhook_url=config.apps_script_webhook_url,
                    timeout_seconds=config.request_timeout_seconds,
                    max_retries=config.request_max_retries,
                )
                response_mod = ResponseModule(
                    log_file=config.alerts_csv_path,
                    notifier=notifier,
                    threshold=threshold,
                    confirmation_required=confirmation_required,
                    cooldown_seconds=cooldown_seconds,
                )
                pipeline = DetectionPipeline(
                    config=config,
                    response_module=response_mod,
                )
                with st.spinner("Validating AIS observations, building 21-feature sequences, and evaluating..."):
                    result = pipeline.run(
                        dataset,
                        pad_short_vessels=pad_short,
                        mock_predictor=_simulated_heuristic_scorer if use_mock_demo else None,
                    )
                st.session_state["last_result"] = result
            except (AISValidationError, TensorFlowRuntimeError, ModelLoadError, ValueError) as exc:
                st.error(f"Pipeline blocked/error: {exc}")
            except Exception as exc:  # noqa: BLE001
                st.exception(exc)

    if "last_result" in st.session_state:
        _render_results(st.session_state["last_result"], config)

    _render_alert_history(config)


if __name__ == "__main__":
    main()
