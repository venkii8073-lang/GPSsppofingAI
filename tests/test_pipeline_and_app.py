"""End-to-end pipeline and application startup tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gps_spoofing.config import load_config
from gps_spoofing.data_input import generate_synthetic_demo_ais
from gps_spoofing.detector import GRUDetector
from gps_spoofing.geo import (
    build_global_ship_folium_map,
    format_dms,
    google_maps_url,
    summarize_global_vessel_locations,
)
from gps_spoofing.pipeline import DetectionPipeline
from gps_spoofing.preprocessing import ScalerWrapper, engineer_features
from gps_spoofing.response import ResponseModule
from tests.conftest import MockKerasGRUModel


def test_end_to_end_pipeline_with_mock_gru_model(tmp_path: Path) -> None:
    config = load_config()
    dataset = generate_synthetic_demo_ais(
        num_normal_vessels=1, num_spoofed_vessels=1, steps_per_vessel=12, seed=7
    )
    assert dataset.is_synthetic is True

    # Fit scaler on engineered features for deterministic shape/range test
    engineered = engineer_features(dataset.dataframe)
    from gps_spoofing.preprocessing import FEATURE_COLUMNS

    scaler = ScalerWrapper().fit(engineered[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32))

    # 12 steps -> 3 windows per vessel -> 6 windows total
    # First vessel (normal): 0.1, 0.1, 0.1; second vessel (spoofed): 0.85, 0.90, 0.95
    probs = np.array([[0.10], [0.10], [0.10], [0.85], [0.90], [0.95]], dtype=np.float32)
    detector = GRUDetector(model=MockKerasGRUModel(probs=probs))
    alerts_csv = tmp_path / "pipeline_alerts.csv"
    response_mod = ResponseModule(log_file=alerts_csv, threshold=0.5, confirmation_required=2)

    pipeline = DetectionPipeline(
        config=config,
        detector=detector,
        scaler=scaler,
        response_module=response_mod,
    )
    result = pipeline.run(dataset)

    assert len(result.predictions_df) == 6
    assert result.inference_mode == "GRU_TENSORFLOW_INFERENCE"
    actions = result.predictions_df["Action"].tolist()
    assert actions == ["NORMAL", "NORMAL", "NORMAL", "PENDING", "CONFIRMED", "CONFIRMED_DEDUPLICATED"]
    assert alerts_csv.is_file()


def test_application_config_and_streamlit_app_startup() -> None:
    config = load_config()
    assert config.sequence_length == 10
    assert config.num_features == 21
    assert config.spoofing_threshold == 0.5
    assert config.confirmation_required == 2

    # Verify Streamlit app module imports and executes cleanly via AppTest
    from streamlit.testing.v1 import AppTest

    app_file = config.project_root / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=60)
    at.run()
    assert not at.exception


def test_global_ship_location_and_google_maps_helpers(tmp_path: Path) -> None:
    assert google_maps_url(35.123456, -75.654321) == "https://www.google.com/maps?q=35.123456,-75.654321"
    assert format_dms(35.5, is_lat=True).endswith('"N')
    assert format_dms(-75.25, is_lat=False).endswith('"W')

    config = load_config()
    dataset = generate_synthetic_demo_ais(
        num_normal_vessels=1, num_spoofed_vessels=1, steps_per_vessel=11, seed=9
    )
    engineered = engineer_features(dataset.dataframe)
    from gps_spoofing.preprocessing import FEATURE_COLUMNS

    scaler = ScalerWrapper().fit(engineered[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32))
    probs = np.array([[0.1], [0.1], [0.85], [0.92]], dtype=np.float32)
    pipeline = DetectionPipeline(
        config=config,
        detector=GRUDetector(model=MockKerasGRUModel(probs=probs)),
        scaler=scaler,
        response_module=ResponseModule(log_file=tmp_path / "geo_alerts.csv"),
    )
    result = pipeline.run(dataset)

    summary = summarize_global_vessel_locations(result.predictions_df)
    assert len(summary) == 2
    assert summary["Google_Maps"].str.startswith("https://www.google.com/maps?q=").all()

    folium_map = build_global_ship_folium_map(result.predictions_df)
    html_out = folium_map._repr_html_()
    assert "Google Maps (Roadmap)" in html_out
    assert "https://www.google.com/maps?q=" in html_out
