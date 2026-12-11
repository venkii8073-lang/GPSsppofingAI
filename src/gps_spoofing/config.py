"""Application configuration and structured logging."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


def _load_dotenv_file(env_path: Path) -> None:
    """Load key=value pairs from a .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def find_project_root(start_dir: Optional[Path] = None) -> Path:
    """Locate the project root by searching upward for Data/ or requirements.txt."""
    current = (start_dir or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in [current, *current.parents]:
        if (candidate / "Data").is_dir() or (candidate / "requirements.txt").is_file():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration for the GPS spoofing detection system."""

    project_root: Path
    model_path: Path
    scaler_path: Path
    alerts_csv_path: Path
    log_file_path: Path
    apps_script_webhook_url: Optional[str]
    head_notification_email: Optional[str]
    secondary_notification_email: Optional[str]
    gmail_sender_email: Optional[str]
    gmail_app_password: Optional[str]
    spoofing_threshold: float
    confirmation_required: int
    alert_cooldown_seconds: int
    sequence_length: int
    num_features: int
    request_timeout_seconds: int
    request_max_retries: int
    log_level: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.spoofing_threshold <= 1.0:
            raise ValueError(
                f"SPOOFING_THRESHOLD must be between 0.0 and 1.0, got {self.spoofing_threshold}"
            )
        if self.confirmation_required < 1:
            raise ValueError(
                f"CONFIRMATION_REQUIRED must be >= 1, got {self.confirmation_required}"
            )
        if self.alert_cooldown_seconds < 0:
            raise ValueError(
                f"ALERT_COOLDOWN_SECONDS must be >= 0, got {self.alert_cooldown_seconds}"
            )
        if self.sequence_length < 1:
            raise ValueError(f"SEQUENCE_LENGTH must be >= 1, got {self.sequence_length}")
        if self.num_features < 1:
            raise ValueError(f"NUM_FEATURES must be >= 1, got {self.num_features}")
        if self.request_timeout_seconds <= 0:
            raise ValueError(
                f"REQUEST_TIMEOUT_SECONDS must be > 0, got {self.request_timeout_seconds}"
            )
        if self.request_max_retries < 0:
            raise ValueError(
                f"REQUEST_MAX_RETRIES must be >= 0, got {self.request_max_retries}"
            )


def _resolve_path(raw_value: str, project_root: Path) -> Path:
    path = Path(raw_value)
    return path if path.is_absolute() else (project_root / path).resolve()


def load_config(project_root: Optional[Path] = None, env_file: Optional[Path] = None) -> AppConfig:
    """Load application configuration from environment variables and optional .env file."""
    root = find_project_root(project_root)
    _load_dotenv_file(env_file or (root / ".env"))

    webhook = os.environ.get("APPS_SCRIPT_WEBHOOK_URL", "").strip() or None
    head_email = os.environ.get("HEAD_NOTIFICATION_EMAIL", "").strip() or None
    secondary_email = os.environ.get("SECONDARY_NOTIFICATION_EMAIL", "").strip() or None
    gmail_sender = os.environ.get("GMAIL_SENDER_EMAIL", "").strip() or None
    gmail_password = os.environ.get("GMAIL_APP_PASSWORD", "").strip() or None

    return AppConfig(
        project_root=root,
        model_path=_resolve_path(
            os.environ.get("MODEL_PATH", "models/gru_spoofing_detector.h5"), root
        ),
        scaler_path=_resolve_path(
            os.environ.get("SCALER_PATH", "models/scaler.joblib"), root
        ),
        alerts_csv_path=_resolve_path(
            os.environ.get("ALERTS_CSV_PATH", "outputs/spoofing_alerts.csv"), root
        ),
        log_file_path=_resolve_path(
            os.environ.get("LOG_FILE_PATH", "logs/gps_spoofing.log"), root
        ),
        apps_script_webhook_url=webhook,
        head_notification_email=head_email,
        secondary_notification_email=secondary_email,
        gmail_sender_email=gmail_sender,
        gmail_app_password=gmail_password,
        spoofing_threshold=float(os.environ.get("SPOOFING_THRESHOLD", "0.5")),
        confirmation_required=int(os.environ.get("CONFIRMATION_REQUIRED", "2")),
        alert_cooldown_seconds=int(os.environ.get("ALERT_COOLDOWN_SECONDS", "300")),
        sequence_length=int(os.environ.get("SEQUENCE_LENGTH", "10")),
        num_features=int(os.environ.get("NUM_FEATURES", "21")),
        request_timeout_seconds=int(os.environ.get("REQUEST_TIMEOUT_SECONDS", "10")),
        request_max_retries=int(os.environ.get("REQUEST_MAX_RETRIES", "2")),
        log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    )


def configure_logging(config: Optional[AppConfig] = None) -> logging.Logger:
    """Configure structured logging to stderr and rotating log file."""
    logger = logging.getLogger("gps_spoofing")
    level_name = config.log_level if config else os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if config is not None:
        config.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            config.log_file_path,
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
