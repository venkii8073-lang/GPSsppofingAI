"""Tests for ResponseModule confirmation state machine, CSV logging, and email notifier."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from gps_spoofing.notifier import (
    AppsScriptNotifier,
    GmailSMTPNotifier,
    build_unconditional_ships_report,
    gmail_compose_url,
    normalize_recipients,
)
from gps_spoofing.response import ALERT_CSV_HEADERS, ResponseModule


def _make_mock_response(
    status_code: int = 200, text: str = '{"status":"ok"}', url: str = "https://script.example/exec"
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    resp.url = url
    resp.json.return_value = {"status": "ok"} if "ok" in text else {"status": "error"}
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"HTTP {status_code}", response=resp
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_normal_and_suspicious_and_consecutive_confirmation_with_dedup(tmp_path: Path) -> None:
    csv_path = tmp_path / "alerts.csv"
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _make_mock_response(200, '{"status":"ok"}')

    notifier = AppsScriptNotifier(
        webhook_url="https://script.example/macros/s/demo/exec",
        timeout_seconds=5,
        max_retries=1,
        session=session,
    )
    rm = ResponseModule(
        log_file=csv_path,
        notifier=notifier,
        threshold=0.5,
        confirmation_required=2,
        cooldown_seconds=300,
    )

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Normal observation
    r1 = rm.handle_prediction("V_100", 35.0, -75.0, 0.12, now=t0)
    assert r1.action == "NORMAL"
    assert not r1.email_sent
    assert session.get.call_count == 0

    # 2. First suspicious observation -> PENDING
    r2 = rm.handle_prediction("V_100", 35.1, -75.1, 0.78, now=t0 + timedelta(seconds=10))
    assert r2.action == "PENDING"
    assert not r2.email_sent
    assert session.get.call_count == 0

    # 3. Second consecutive suspicious observation -> CONFIRMED + email sent
    r3 = rm.handle_prediction("V_100", 35.2, -75.2, 0.91, now=t0 + timedelta(seconds=20))
    assert r3.action == "CONFIRMED"
    assert r3.email_sent
    assert session.get.call_count == 1

    # 4. Third consecutive suspicious observation within cooldown -> deduplicated
    r4 = rm.handle_prediction("V_100", 35.3, -75.3, 0.94, now=t0 + timedelta(seconds=30))
    assert r4.action == "CONFIRMED_DEDUPLICATED"
    assert not r4.email_sent
    assert session.get.call_count == 1

    # Verify UTC timezone-aware timestamp and CSV logging
    history = pd.read_csv(csv_path)
    assert list(history.columns) == ALERT_CSV_HEADERS
    assert len(history) == 4
    assert "+00:00" in str(history.iloc[0]["Timestamp"])


def test_reset_after_negative_detection_and_multi_vessel_independence(tmp_path: Path) -> None:
    csv_path = tmp_path / "alerts.csv"
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _make_mock_response(200, '{"status":"ok"}')
    notifier = AppsScriptNotifier(webhook_url="https://script.example/exec", session=session)
    rm = ResponseModule(log_file=csv_path, notifier=notifier, threshold=0.5, confirmation_required=2)

    # Vessel A gets 1 positive (PENDING)
    assert rm.handle_prediction("Vessel_A", 10.0, 20.0, 0.85).action == "PENDING"
    # Vessel B gets 1 positive (independent: still PENDING, does NOT confirm Vessel A!)
    assert rm.handle_prediction("Vessel_B", 11.0, 21.0, 0.90).action == "PENDING"
    # Vessel B gets a negative -> RESET
    assert rm.handle_prediction("Vessel_B", 11.0, 21.0, 0.10).action == "RESET"
    # Vessel A is unaffected by Vessel B's reset -> 2nd positive for Vessel A CONFIRMS
    r_a2 = rm.handle_prediction("Vessel_A", 10.1, 20.1, 0.88)
    assert r_a2.action == "CONFIRMED"
    assert r_a2.email_sent is True
    # Vessel B needs 2 fresh positives after reset
    assert rm.handle_prediction("Vessel_B", 11.1, 21.1, 0.92).action == "PENDING"
    assert session.get.call_count == 1


def test_email_failure_handling_and_retries(tmp_path: Path) -> None:
    # 500 server error retries then fails
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _make_mock_response(500, "Internal Server Error")
    notifier = AppsScriptNotifier(
        webhook_url="https://script.example/exec",
        timeout_seconds=1,
        max_retries=2,
        session=session,
    )
    res = notifier.send_alert(
        vessel_id="V_ERR", lat=10.0, lon=20.0, prob=0.95, timestamp="2026-01-01T00:00:00+00:00"
    )
    assert res.sent is False
    assert res.status_code == 500
    assert res.attempts == 3
    assert session.get.call_count == 3

    # Google login HTML redirect rejected even with status 200
    session_html = MagicMock(spec=requests.Session)
    session_html.get.return_value = _make_mock_response(
        200, "<html><title>Sign in</title></html>", url="https://accounts.google.com/ServiceLogin"
    )
    notifier_html = AppsScriptNotifier(
        webhook_url="https://script.example/exec", max_retries=0, session=session_html
    )
    res_html = notifier_html.send_alert(
        vessel_id="V_AUTH", lat=10.0, lon=20.0, prob=0.95, timestamp="2026-01-01T00:00:00+00:00"
    )
    assert res_html.sent is False
    assert "login" in (res_html.error or "").lower()

    # Network timeout handled honestly
    session_timeout = MagicMock(spec=requests.Session)
    session_timeout.get.side_effect = requests.exceptions.Timeout("Timed out")
    notifier_to = AppsScriptNotifier(
        webhook_url="https://script.example/exec", max_retries=1, session=session_timeout
    )
    res_to = notifier_to.send_alert(
        vessel_id="V_TO", lat=10.0, lon=20.0, prob=0.95, timestamp="2026-01-01T00:00:00+00:00"
    )
    assert res_to.sent is False
    assert "Timeout" in (res_to.error or "")


def test_invalid_csv_schema_raises_error(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad_alerts.csv"
    bad_csv.write_text("col1,col2\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid alert CSV schema"):
        ResponseModule(log_file=bad_csv)


def test_head_unconditional_ships_digest_apps_script_and_smtp() -> None:
    preds_df = pd.DataFrame(
        [
            {
                "Vessel_ID": "V_OK",
                "Observation_Timestamp": "2026-01-01T00:00:00+00:00",
                "Latitude": 35.0,
                "Longitude": -75.0,
                "SOG": 10.0,
                "COG": 90.0,
                "Heading": 90.0,
                "Spoofing_Prob": 0.12,
                "Action": "NORMAL",
            },
            {
                "Vessel_ID": "V_PEND",
                "Observation_Timestamp": "2026-01-01T00:01:00+00:00",
                "Latitude": 36.5,
                "Longitude": -74.5,
                "SOG": 25.0,
                "COG": 180.0,
                "Heading": 180.0,
                "Spoofing_Prob": 0.72,
                "Action": "PENDING",
            },
            {
                "Vessel_ID": "V_CONF",
                "Observation_Timestamp": "2026-01-01T00:02:00+00:00",
                "Latitude": 37.5,
                "Longitude": -73.5,
                "SOG": 40.0,
                "COG": 270.0,
                "Heading": 270.0,
                "Spoofing_Prob": 0.96,
                "Action": "CONFIRMED",
            },
        ]
    )

    flagged_only = build_unconditional_ships_report(
        preds_df,
        recipient="head@gmail.com",
        data_source="real_ais",
        include_all_ships=False,
    )
    assert flagged_only.flagged_ships_count == 2
    assert flagged_only.total_ships_count == 3
    assert len(flagged_only.ships_df) == 2
    assert "V_OK" not in flagged_only.text_body
    assert "https://www.google.com/maps?q=37.500000,-73.500000" in flagged_only.text_body

    # Apps Script POST success
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _make_mock_response(200, '{"status":"ok"}')
    apps_notifier = AppsScriptNotifier(
        webhook_url="https://script.example/exec", max_retries=0, session=session
    )
    res_apps = apps_notifier.send_head_digest(flagged_only)
    assert res_apps.sent is True
    assert session.post.call_count == 1

    # Gmail SMTP SSL success
    fake_server = MagicMock()
    fake_factory = MagicMock()
    fake_factory.return_value.__enter__.return_value = fake_server
    smtp_ok = GmailSMTPNotifier(
        sender_email="ops@gmail.com",
        app_password="app-password",
        smtp_factory=fake_factory,
    )
    res_smtp = smtp_ok.send_digest(flagged_only)
    assert res_smtp.sent is True
    assert fake_server.login.call_count == 1
    assert fake_server.send_message.call_count == 1

    # Gmail SMTP failure handled honestly
    bad_factory = MagicMock(side_effect=RuntimeError("SMTP auth rejected"))
    smtp_fail = GmailSMTPNotifier(
        sender_email="ops@gmail.com",
        app_password="wrong password",
        smtp_factory=bad_factory,
    )
    assert smtp_fail.app_password == "wrongpassword"
    res_fail = smtp_fail.send_digest(flagged_only)
    assert res_fail.sent is False
    assert "SMTP auth rejected" in (res_fail.error or "")

    # Gmail SMTP falls back from 465 SSL disconnect to 587 STARTTLS
    ssl_fail_factory = MagicMock(side_effect=OSError("465 dropped"))
    starttls_server = MagicMock()
    starttls_factory = MagicMock()
    starttls_factory.return_value.__enter__.return_value = starttls_server
    smtp_fallback = GmailSMTPNotifier(
        sender_email="ops@gmail.com",
        app_password="abcd efgh ijkl mnop",
        smtp_factory=ssl_fail_factory,
        starttls_factory=starttls_factory,
    )
    smtp_fallback._using_custom_factory = False
    res_fb = smtp_fallback.send_digest(flagged_only)
    assert res_fb.sent is True
    assert res_fb.attempts == 2
    assert starttls_server.starttls.call_count == 1
    assert starttls_server.login.call_count == 1

    # Two recipients + custom editable message + Gmail Web compose URL
    two_recips = normalize_recipients(["head1@gmail.com", "head2@gmail.com, head1@gmail.com"])
    assert two_recips == ["head1@gmail.com", "head2@gmail.com"]

    two_report = build_unconditional_ships_report(
        preds_df,
        recipient=two_recips,
        data_source="real_ais",
        include_all_ships=False,
    )
    assert two_report.recipient_list() == ["head1@gmail.com", "head2@gmail.com"]

    starttls_server.reset_mock()
    res_custom = smtp_fallback.send_digest(
        two_report,
        custom_subject="Custom Alert Subject",
        custom_text_body="Edited message body with ship details.",
    )
    assert res_custom.sent is True
    sent_msg = starttls_server.send_message.call_args[0][0]
    assert sent_msg["To"] == "head1@gmail.com, head2@gmail.com"
    assert sent_msg["Subject"] == "Custom Alert Subject"

    compose_url = gmail_compose_url(two_recips, subject="Custom Alert Subject", body="Hello ships")
    assert compose_url.startswith("https://mail.google.com/mail/?")
    assert "head1%40gmail.com%2Chead2%40gmail.com" in compose_url
