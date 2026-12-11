"""Secure Google Apps Script and Gmail SMTP notification clients."""

from __future__ import annotations

import html
import logging
import re
import smtplib
import ssl
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
from urllib.parse import urlencode

import pandas as pd
import requests

from gps_spoofing.geo import summarize_global_vessel_locations

logger = logging.getLogger("gps_spoofing.notifier")

UNCONDITIONAL_ACTIONS = {"CONFIRMED", "CONFIRMED_DEDUPLICATED", "PENDING"}


@dataclass(frozen=True)
class NotificationResult:
    """Explicit outcome of an email notification attempt."""

    sent: bool
    status_code: Optional[int]
    attempts: int
    error: Optional[str] = None
    response_excerpt: str = ""


@dataclass(frozen=True)
class HeadFleetEmailReport:
    """Formatted plain-text and HTML fleet digest for one or more Gmail recipients."""

    recipient: str
    subject: str
    text_body: str
    html_body: str
    flagged_ships_count: int
    total_ships_count: int
    ships_df: pd.DataFrame
    recipients: tuple[str, ...] = ()

    def recipient_list(self) -> List[str]:
        if self.recipients:
            return [r.strip() for r in self.recipients if r and r.strip()]
        return [r.strip() for r in self.recipient.split(",") if r.strip()]


def normalize_recipients(recipients: Union[str, Sequence[str]]) -> List[str]:
    """Parse one or more email addresses, preserving order and removing duplicates."""
    raw_items = [recipients] if isinstance(recipients, str) else list(recipients)
    result: List[str] = []
    seen = set()
    for item in raw_items:
        for part in str(item).split(","):
            addr = part.strip()
            if addr and addr.lower() not in seen:
                seen.add(addr.lower())
                result.append(addr)
    return result


def gmail_compose_url(
    recipients: Union[str, Sequence[str]],
    *,
    subject: str,
    body: str,
) -> str:
    """Build a direct Gmail Web compose URL pre-filled with recipients, subject, and body."""
    to_list = normalize_recipients(recipients)
    query = urlencode(
        {
            "view": "cm",
            "fs": "1",
            "to": ",".join(to_list),
            "su": subject,
            "body": body[:1600],
        }
    )
    return f"https://mail.google.com/mail/?{query}"


def build_unconditional_ships_report(
    predictions_df: pd.DataFrame,
    *,
    recipient: Union[str, Sequence[str]],
    data_source: str = "real_ais",
    inference_mode: str = "GRU_TENSORFLOW_INFERENCE",
    include_all_ships: bool = True,
) -> HeadFleetEmailReport:
    """Build a Main Head Gmail report covering unconditional (flagged) ships and fleet positions."""
    summary_df = summarize_global_vessel_locations(predictions_df)
    if summary_df.empty:
        flagged_df = summary_df
    else:
        flagged_df = summary_df[
            summary_df["Latest_Action"].isin(UNCONDITIONAL_ACTIONS)
            | (summary_df["Max_Spoofing_Prob"] >= 0.5)
        ].copy()

    report_df = summary_df if include_all_ships else flagged_df
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    subject = (
        f"[MASS GPS Alert] {len(flagged_df)} Flagged/Unconditional Ship(s) "
        f"of {len(summary_df)} Vessel(s) ({data_source})"
    )

    lines = [
        "MASS GPS Spoofing Detection - Main Head Fleet Notification",
        f"Generated: {now_utc}",
        f"Data Source: {data_source}",
        f"Inference Mode: {inference_mode}",
        f"Flagged / Unconditional Ships: {len(flagged_df)} / {len(summary_df)}",
        "",
    ]

    if report_df.empty:
        lines.append("No ships matched the selection criteria in this run.")
    else:
        for _, row in report_df.iterrows():
            lines.append(
                f"- Vessel: {row['Vessel_ID']} | Status: {row['Latest_Action']} | "
                f"Max Prob: {float(row['Max_Spoofing_Prob']):.3f} | "
                f"Global Pos: {float(row['Latitude']):.6f}, {float(row['Longitude']):.6f} "
                f"({row['Coordinates_DMS']}) | SOG: {float(row['SOG']):.1f} kn | "
                f"Google Maps: {row['Google_Maps']}"
            )

    text_body = "\n".join(lines)

    html_rows = []
    for _, row in report_df.iterrows():
        action = str(row["Latest_Action"])
        badge_color = (
            "#d93025"
            if action in {"CONFIRMED", "CONFIRMED_DEDUPLICATED"}
            else ("#e37400" if action == "PENDING" else "#188038")
        )
        gmap_url = html.escape(str(row["Google_Maps"]))
        html_rows.append(
            "<tr>"
            f"<td>{html.escape(str(row['Vessel_ID']))}</td>"
            f"<td style='color:{badge_color};font-weight:bold'>{html.escape(action)}</td>"
            f"<td>{float(row['Max_Spoofing_Prob']):.3f}</td>"
            f"<td>{float(row['Latitude']):.6f}, {float(row['Longitude']):.6f}<br>"
            f"<small>{html.escape(str(row['Coordinates_DMS']))}</small></td>"
            f"<td>{float(row['SOG']):.1f} kn</td>"
            f"<td><a href='{gmap_url}'>Open Google Maps</a></td>"
            "</tr>"
        )

    table_html = (
        "<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;font-family:Arial,sans-serif;font-size:13px;'>"
        "<thead style='background:#f1f3f4;'>"
        "<tr><th>Vessel ID</th><th>Status</th><th>Max Prob</th><th>Global Location</th><th>SOG</th><th>Google Maps</th></tr>"
        "</thead>"
        f"<tbody>{''.join(html_rows) if html_rows else '<tr><td colspan=\"6\">No ships in report.</td></tr>'}</tbody>"
        "</table>"
    )

    html_body = (
        "<div style='font-family:Arial,sans-serif;font-size:14px;'>"
        "<h3>MASS GPS Spoofing Detection - Main Head Notification</h3>"
        f"<p><b>Generated:</b> {html.escape(now_utc)}<br>"
        f"<b>Data Source:</b> {html.escape(data_source)}<br>"
        f"<b>Inference Mode:</b> {html.escape(inference_mode)}<br>"
        f"<b>Flagged / Unconditional Ships:</b> {len(flagged_df)} of {len(summary_df)}</p>"
        f"{table_html}"
        "</div>"
    )

    recipient_list = normalize_recipients(recipient)
    return HeadFleetEmailReport(
        recipient=", ".join(recipient_list),
        subject=subject,
        text_body=text_body,
        html_body=html_body,
        flagged_ships_count=len(flagged_df),
        total_ships_count=len(summary_df),
        ships_df=report_df,
        recipients=tuple(recipient_list),
    )


class AppsScriptNotifier:
    """Dispatches confirmed spoofing alerts and fleet digests to a Google Apps Script webhook."""

    def __init__(
        self,
        *,
        webhook_url: Optional[str],
        timeout_seconds: int = 10,
        max_retries: int = 2,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.webhook_url = (webhook_url or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._session = session or requests.Session()

    @property
    def is_configured(self) -> bool:
        return self.webhook_url is not None

    def send_alert(
        self,
        *,
        vessel_id: str,
        lat: float,
        lon: float,
        prob: float,
        timestamp: str,
        recipient: Optional[str] = None,
    ) -> NotificationResult:
        """Send an individual confirmed alert notification via Apps Script GET."""
        if not self.webhook_url:
            logger.info(
                "Notification skipped for vessel=%s (APPS_SCRIPT_WEBHOOK_URL not configured).",
                vessel_id,
            )
            return NotificationResult(
                sent=False,
                status_code=None,
                attempts=0,
                error="Webhook URL not configured.",
            )

        params: Dict[str, str] = {
            "vesselId": str(vessel_id),
            "lat": f"{float(lat):.6f}",
            "lon": f"{float(lon):.6f}",
            "prob": f"{float(prob):.6f}",
            "timestamp": timestamp,
        }
        if recipient:
            params["recipient"] = recipient.strip()

        return self._dispatch_with_retries(
            request_fn=lambda: self._session.get(
                self.webhook_url,
                params=params,
                timeout=self.timeout_seconds,
            ),
            context_label=f"vessel={vessel_id}",
        )

    def send_head_digest(self, report: HeadFleetEmailReport) -> NotificationResult:
        """Send a Main Head fleet/unconditional-ships digest via Apps Script POST."""
        if not self.webhook_url:
            return NotificationResult(
                sent=False,
                status_code=None,
                attempts=0,
                error="APPS_SCRIPT_WEBHOOK_URL is not configured.",
            )
        if not report.recipient:
            return NotificationResult(
                sent=False,
                status_code=None,
                attempts=0,
                error="Main Head Gmail recipient email is required.",
            )

        payload: Dict[str, Any] = {
            "action": "head_digest",
            "recipient": report.recipient,
            "subject": report.subject,
            "textBody": report.text_body,
            "htmlBody": report.html_body,
            "flaggedShipsCount": report.flagged_ships_count,
            "totalShipsCount": report.total_ships_count,
            "ships": report.ships_df.to_dict(orient="records"),
        }

        return self._dispatch_with_retries(
            request_fn=lambda: self._session.post(
                self.webhook_url,
                json=payload,
                timeout=self.timeout_seconds,
            ),
            context_label=f"head_digest({report.recipient})",
        )

    def _dispatch_with_retries(
        self,
        *,
        request_fn: Callable[[], requests.Response],
        context_label: str,
    ) -> NotificationResult:
        last_error: Optional[str] = None
        last_status: Optional[int] = None
        total_attempts = self.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            try:
                response = request_fn()
                last_status = response.status_code
                response.raise_for_status()

                valid, reason = self._validate_response_body(response)
                excerpt = (response.text or "")[:200]
                if not valid:
                    last_error = reason
                    logger.warning(
                        "Notification rejected by response validation for %s (status=%s, attempt=%s/%s): %s",
                        context_label,
                        last_status,
                        attempt,
                        total_attempts,
                        reason,
                    )
                    break

                logger.info(
                    "Email notification dispatched for %s (status=%s, attempt=%s)",
                    context_label,
                    last_status,
                    attempt,
                )
                return NotificationResult(
                    sent=True,
                    status_code=last_status,
                    attempts=attempt,
                    error=None,
                    response_excerpt=excerpt,
                )
            except requests.exceptions.HTTPError as exc:
                last_error = f"HTTP {last_status}: {exc}"
                logger.warning(
                    "Notification HTTP error for %s (attempt=%s/%s): %s",
                    context_label,
                    attempt,
                    total_attempts,
                    last_error,
                )
                if last_status is not None and 400 <= last_status < 500 and last_status != 429:
                    break
            except requests.exceptions.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Notification network error for %s (attempt=%s/%s): %s",
                    context_label,
                    attempt,
                    total_attempts,
                    last_error,
                )

            if attempt < total_attempts:
                time.sleep(min(0.5 * attempt, 2.0))

        logger.error(
            "Failed to send email notification for %s after %s attempt(s): %s",
            context_label,
            total_attempts,
            last_error,
        )
        return NotificationResult(
            sent=False,
            status_code=last_status,
            attempts=total_attempts,
            error=last_error or "Unknown notification failure",
        )

    @staticmethod
    def _validate_response_body(response: requests.Response) -> tuple[bool, str]:
        text = (response.text or "").strip()
        lower = text.lower()

        if "accounts.google.com" in str(getattr(response, "url", "")).lower():
            return False, "Redirected to Google login page (Apps Script permissions)."
        if "<html" in lower and (
            "error" in lower or "sign in" in lower or "script function not found" in lower
        ):
            return False, "Received HTML error or authentication page instead of Apps Script confirmation."

        if text.startswith("{"):
            try:
                data = response.json()
                if isinstance(data, dict):
                    status_val = str(data.get("status", "")).lower()
                    if status_val in {"error", "fail", "failed"} or data.get("ok") is False:
                        return False, f"Webhook returned failure payload: {text[:160]}"
            except ValueError:
                return False, "Malformed JSON response from webhook."

        return True, "OK"


class GmailSMTPNotifier:
    """Sends Main Head Gmail notifications via smtp.gmail.com (SSL 465 with STARTTLS 587 fallback)."""

    def __init__(
        self,
        *,
        sender_email: Optional[str],
        app_password: Optional[str],
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 465,
        timeout_seconds: int = 20,
        smtp_factory: Optional[Callable[..., Any]] = None,
        starttls_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.sender_email = (sender_email or "").strip() or None
        raw_pass = (app_password or "").strip()
        self.app_password = re.sub(r"\s+", "", raw_pass) or None
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.timeout_seconds = max(int(timeout_seconds), 20)
        self._smtp_factory = smtp_factory or smtplib.SMTP_SSL
        self._starttls_factory = starttls_factory or smtplib.SMTP
        self._using_custom_factory = smtp_factory is not None

    @property
    def is_configured(self) -> bool:
        return self.sender_email is not None and self.app_password is not None

    def send_digest(
        self,
        report: HeadFleetEmailReport,
        *,
        custom_subject: Optional[str] = None,
        custom_text_body: Optional[str] = None,
    ) -> NotificationResult:
        """Send a fleet report via Gmail SMTP (465 SSL -> 587 STARTTLS fallback)."""
        if not self.sender_email or not self.app_password:
            return NotificationResult(
                sent=False,
                status_code=None,
                attempts=0,
                error="GMAIL_SENDER_EMAIL or GMAIL_APP_PASSWORD not configured.",
            )
        to_addrs = report.recipient_list()
        if not to_addrs or any("@" not in addr for addr in to_addrs):
            return NotificationResult(
                sent=False,
                status_code=None,
                attempts=0,
                error="Please provide valid Gmail recipient address(es).",
            )

        subject = (custom_subject if custom_subject is not None else report.subject).strip()
        text_body = custom_text_body if custom_text_body is not None else report.text_body

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender_email
        msg["To"] = ", ".join(to_addrs)
        msg.set_content(text_body)
        if custom_text_body is None:
            msg.add_alternative(report.html_body, subtype="html")
        else:
            escaped = html.escape(text_body).replace("\n", "<br>")
            msg.add_alternative(
                f"<div style='font-family:Arial,sans-serif;font-size:14px;line-height:1.5'>{escaped}</div>",
                subtype="html",
            )

        modes = [("ssl_465", self.smtp_port)]
        if not self._using_custom_factory:
            modes.append(("starttls_587", 587))

        errors = []
        attempts = 0
        context = ssl.create_default_context()

        for mode, port in modes:
            attempts += 1
            stage = "connect"
            try:
                if mode == "ssl_465":
                    kwargs: Dict[str, Any] = {"timeout": self.timeout_seconds}
                    if not self._using_custom_factory:
                        kwargs["context"] = context
                    with self._smtp_factory(self.smtp_host, port, **kwargs) as server:
                        stage = "ehlo"
                        server.ehlo()
                        stage = "login"
                        server.login(self.sender_email, self.app_password)
                        stage = "send_message"
                        server.send_message(msg)
                else:
                    with self._starttls_factory(
                        self.smtp_host, port, timeout=self.timeout_seconds
                    ) as server:
                        stage = "ehlo"
                        server.ehlo()
                        stage = "starttls"
                        server.starttls(context=context)
                        server.ehlo()
                        stage = "login"
                        server.login(self.sender_email, self.app_password)
                        stage = "send_message"
                        server.send_message(msg)

                logger.info(
                    "Gmail SMTP digest sent to %s via %s (attempt=%s)",
                    report.recipient,
                    mode,
                    attempts,
                )
                return NotificationResult(
                    sent=True,
                    status_code=250,
                    attempts=attempts,
                    error=None,
                    response_excerpt=f"SMTP 250 OK ({mode})",
                )
            except smtplib.SMTPAuthenticationError as exc:
                err = (
                    f"SMTPAuthenticationError ({mode}/{stage}): Gmail rejected credentials. "
                    "Use a 16-character Google App Password (with 2-Step Verification enabled), "
                    f"not your regular Gmail password. Details: {exc}"
                )
                logger.error("Gmail SMTP auth failed for %s: %s", report.recipient, err)
                return NotificationResult(
                    sent=False,
                    status_code=535,
                    attempts=attempts,
                    error=err,
                )
            except Exception as exc:  # noqa: BLE001
                err = f"{mode}/{stage} -> {type(exc).__name__}: {exc}"
                errors.append(err)
                logger.warning("Gmail SMTP attempt %s failed for %s: %s", attempts, report.recipient, err)

        combined_err = " | ".join(errors)
        logger.error("All Gmail SMTP attempts failed for %s: %s", report.recipient, combined_err)
        return NotificationResult(
            sent=False,
            status_code=None,
            attempts=attempts,
            error=combined_err,
        )
