"""Per-vessel confirmation engine, alert deduplication, and CSV alert logging."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from gps_spoofing.notifier import AppsScriptNotifier, NotificationResult

logger = logging.getLogger("gps_spoofing.response")

ALERT_CSV_HEADERS = [
    "Timestamp",
    "Vessel_ID",
    "Latitude",
    "Longitude",
    "Prob",
    "Action",
    "Note",
    "Data_Source",
]


@dataclass
class VesselState:
    """Tracks consecutive spoofing detections and cooldown state for one vessel."""

    consecutive_positives: int = 0
    confirmed_active: bool = False
    last_alert_at: Optional[datetime] = None


@dataclass(frozen=True)
class AlertRecord:
    """Single detection outcome recorded to alert history."""

    timestamp: str
    vessel_id: str
    latitude: float
    longitude: float
    prob: float
    action: str
    note: str
    data_source: str
    email_sent: bool = False


class ResponseModule:
    """Stateful per-vessel spoofing confirmation, CSV logger, and notification dispatcher."""

    def __init__(
        self,
        *,
        log_file: Path,
        notifier: Optional[AppsScriptNotifier] = None,
        threshold: float = 0.5,
        confirmation_required: int = 2,
        cooldown_seconds: int = 300,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        if confirmation_required < 1:
            raise ValueError(
                f"confirmation_required must be >= 1, got {confirmation_required}"
            )
        if cooldown_seconds < 0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown_seconds}")

        self.log_file = Path(log_file)
        self.notifier = notifier
        self.threshold = float(threshold)
        self.confirmation_required = int(confirmation_required)
        self.cooldown_seconds = int(cooldown_seconds)
        self.states: Dict[str, VesselState] = defaultdict(VesselState)
        self._ensure_csv_initialized()

    def _ensure_csv_initialized(self) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_file.exists() or self.log_file.stat().st_size == 0:
            with self.log_file.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(ALERT_CSV_HEADERS)
            return

        # Validate header on existing alert CSV
        with self.log_file.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
        if header is None:
            raise ValueError(f"Alert CSV '{self.log_file}' is unreadable.")
        required_core = {"Timestamp", "Vessel_ID", "Latitude", "Longitude", "Prob", "Action", "Note"}
        if not required_core.issubset(set(header)):
            raise ValueError(
                f"Invalid alert CSV schema in '{self.log_file}': found headers {header}"
            )

    @staticmethod
    def _validate_prediction_inputs(
        vessel_id: str, lat: float, lon: float, prob: float
    ) -> None:
        if not str(vessel_id).strip():
            raise ValueError("vessel_id cannot be empty.")
        if not (np.isfinite(lat) and -90.0 <= float(lat) <= 90.0):
            raise ValueError(f"Latitude out of range [-90, 90]: {lat}")
        if not (np.isfinite(lon) and -180.0 <= float(lon) <= 180.0):
            raise ValueError(f"Longitude out of range [-180, 180]: {lon}")
        if not (np.isfinite(prob) and 0.0 <= float(prob) <= 1.0):
            raise ValueError(f"Spoofing probability must be in [0, 1]: {prob}")

    def handle_prediction(
        self,
        vessel_id: str,
        lat: float,
        lon: float,
        prob: float,
        *,
        data_source: str = "real_ais",
        now: Optional[datetime] = None,
    ) -> AlertRecord:
        """Evaluate one prediction against per-vessel confirmation rules and log outcome."""
        self._validate_prediction_inputs(vessel_id, lat, lon, prob)
        vessel_key = str(vessel_id).strip()
        prob_val = float(prob)
        lat_val = float(lat)
        lon_val = float(lon)

        current_time = now or datetime.now(timezone.utc)
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=timezone.utc)
        timestamp_iso = current_time.astimezone(timezone.utc).isoformat()

        state = self.states[vessel_key]
        email_sent = False

        if prob_val >= self.threshold:
            state.consecutive_positives += 1
            if state.consecutive_positives >= self.confirmation_required:
                within_cooldown = (
                    state.confirmed_active
                    and state.last_alert_at is not None
                    and (current_time - state.last_alert_at).total_seconds()
                    < self.cooldown_seconds
                )
                if within_cooldown:
                    action = "CONFIRMED_DEDUPLICATED"
                    note = (
                        f"Confirmed spoofing ongoing (count={state.consecutive_positives}); "
                        f"notification suppressed within {self.cooldown_seconds}s cooldown"
                    )
                else:
                    action = "CONFIRMED"
                    email_result = self._dispatch_notification(
                        vessel_id=vessel_key,
                        lat=lat_val,
                        lon=lon_val,
                        prob=prob_val,
                        timestamp=timestamp_iso,
                    )
                    email_sent = email_result.sent
                    if email_result.sent:
                        email_tag = f"email_sent(status={email_result.status_code})"
                    elif email_result.attempts == 0:
                        email_tag = "email_skipped(not_configured)"
                    else:
                        email_tag = f"email_failed({email_result.error})"
                    note = (
                        f"Confirmed after {state.consecutive_positives} consecutive detections; "
                        f"{email_tag}"
                    )
                    state.confirmed_active = True
                    state.last_alert_at = current_time
            else:
                action = "PENDING"
                note = f"count={state.consecutive_positives}/{self.confirmation_required}"
        else:
            had_activity = state.consecutive_positives > 0 or state.confirmed_active
            state.consecutive_positives = 0
            state.confirmed_active = False
            action = "RESET" if had_activity else "NORMAL"
            note = (
                "Reset consecutive counter after normal observation"
                if had_activity
                else "Normal observation"
            )

        record = AlertRecord(
            timestamp=timestamp_iso,
            vessel_id=vessel_key,
            latitude=lat_val,
            longitude=lon_val,
            prob=prob_val,
            action=action,
            note=note,
            data_source=data_source,
            email_sent=email_sent,
        )
        self._append_csv_record(record)
        logger.info(
            "vessel=%s action=%s prob=%.4f lat=%.6f lon=%.6f note=%s",
            record.vessel_id,
            record.action,
            record.prob,
            record.latitude,
            record.longitude,
            record.note,
        )
        return record

    def _dispatch_notification(
        self,
        *,
        vessel_id: str,
        lat: float,
        lon: float,
        prob: float,
        timestamp: str,
    ) -> NotificationResult:
        if self.notifier is None:
            return NotificationResult(
                sent=False,
                status_code=None,
                attempts=0,
                error="Notifier not configured.",
            )
        return self.notifier.send_alert(
            vessel_id=vessel_id,
            lat=lat,
            lon=lon,
            prob=prob,
            timestamp=timestamp,
        )

    def _append_csv_record(self, record: AlertRecord) -> None:
        self._ensure_csv_initialized()
        with self.log_file.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    record.timestamp,
                    record.vessel_id,
                    record.latitude,
                    record.longitude,
                    record.prob,
                    record.action,
                    record.note,
                    record.data_source,
                ]
            )

    def read_history(self) -> pd.DataFrame:
        """Load alert history CSV safely into a pandas DataFrame."""
        if not self.log_file.is_file():
            return pd.DataFrame(columns=ALERT_CSV_HEADERS)
        return pd.read_csv(self.log_file)

    def reset_vessel(self, vessel_id: str) -> None:
        """Clear stored state for a specific vessel."""
        self.states.pop(str(vessel_id).strip(), None)

    def get_active_summary(self) -> Dict[str, List[str]]:
        """Return currently pending and confirmed vessel IDs."""
        pending: List[str] = []
        confirmed: List[str] = []
        for vid, state in self.states.items():
            if state.confirmed_active:
                confirmed.append(vid)
            elif state.consecutive_positives > 0:
                pending.append(vid)
        return {"pending": pending, "confirmed": confirmed}
