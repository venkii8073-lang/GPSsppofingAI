"""Feature engineering, scaling, and sequence creation matching the GRU training pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("gps_spoofing.preprocessing")

# Exact 21 features in exact order used in Jyputer notebook/Train_Advanced_Models_.ipynb
FEATURE_COLUMNS: Tuple[str, ...] = (
    "LAT",
    "LON",
    "SOG",
    "COG",
    "Heading",
    "speed_calc",
    "acceleration",
    "delta_heading",
    "speed_ma",
    "acceleration_ma",
    "delta_heading_ma",
    "LAT_pred",
    "LON_pred",
    "prediction_error",
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "weekday",
)

EARTH_RADIUS_METERS = 6_371_000.0


def haversine_meters(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized great-circle distance in meters."""
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    return EARTH_RADIUS_METERS * c


def engineer_features(
    df: pd.DataFrame, *, recompute_kinematics: bool = False
) -> pd.DataFrame:
    """Ensure all 21 GRU feature columns exist and are finite float32-compatible."""
    work = df.copy()
    work["BaseDateTime"] = pd.to_datetime(work["BaseDateTime"], errors="coerce")
    work.sort_values(by=["MMSI", "BaseDateTime"], inplace=True)
    work.reset_index(drop=True, inplace=True)

    if "speed_ma" not in work.columns and "speed_calc_ma" in work.columns:
        work["speed_ma"] = work["speed_calc_ma"]

    kinematic_cols = (
        "speed_calc",
        "acceleration",
        "delta_heading",
        "speed_ma",
        "acceleration_ma",
        "delta_heading_ma",
        "LAT_pred",
        "LON_pred",
        "prediction_error",
    )

    if recompute_kinematics or not all(col in work.columns for col in kinematic_cols):
        work = _compute_per_vessel_kinematics(work)

    # Temporal features matching Train_Advanced_Models_.ipynb lines 55-61
    dt = work["BaseDateTime"].dt
    work["year"] = dt.year
    work["month"] = dt.month
    work["day"] = dt.day
    work["hour"] = dt.hour
    work["minute"] = dt.minute
    work["second"] = dt.second
    work["weekday"] = dt.weekday

    for col in FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work[list(FEATURE_COLUMNS)] = (
        work[list(FEATURE_COLUMNS)].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    return work


def _compute_per_vessel_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-vessel kinematic and dead-reckoning prediction features."""
    work = df.copy()
    grouped = work.groupby("MMSI", sort=False)

    delta_time = grouped["BaseDateTime"].diff().dt.total_seconds()
    prev_lat = grouped["LAT"].shift(1)
    prev_lon = grouped["LON"].shift(1)

    dist = haversine_meters(
        prev_lat.to_numpy(dtype=np.float64),
        prev_lon.to_numpy(dtype=np.float64),
        work["LAT"].to_numpy(dtype=np.float64),
        work["LON"].to_numpy(dtype=np.float64),
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        speed_calc = np.where((delta_time > 0) & np.isfinite(dist), dist / delta_time, work["SOG"])
    work["speed_calc"] = np.nan_to_num(speed_calc, nan=0.0, posinf=0.0, neginf=0.0)

    work["acceleration"] = (
        work.groupby("MMSI", sort=False)["speed_calc"].diff() / delta_time.replace(0, np.nan)
    ).fillna(0.0)

    heading_diff = grouped["Heading"].diff()
    work["delta_heading"] = (((heading_diff + 180.0) % 360.0) - 180.0).fillna(0.0)

    for src_col, dst_col in (
        ("speed_calc", "speed_ma"),
        ("acceleration", "acceleration_ma"),
        ("delta_heading", "delta_heading_ma"),
    ):
        work[dst_col] = work.groupby("MMSI", sort=False)[src_col].transform(
            lambda s: s.rolling(5, min_periods=1).mean()
        )

    lat_rate = (grouped["LAT"].diff() / delta_time.replace(0, np.nan)).fillna(0.0)
    lon_rate = (grouped["LON"].diff() / delta_time.replace(0, np.nan)).fillna(0.0)
    dt_filled = delta_time.fillna(0.0)

    work["LAT_pred"] = (
        prev_lat.fillna(work["LAT"])
        + lat_rate.groupby(work["MMSI"], sort=False).shift(1).fillna(0.0) * dt_filled
    )
    work["LON_pred"] = (
        prev_lon.fillna(work["LON"])
        + lon_rate.groupby(work["MMSI"], sort=False).shift(1).fillna(0.0) * dt_filled
    )
    pred_err = haversine_meters(
        work["LAT_pred"].to_numpy(dtype=np.float64),
        work["LON_pred"].to_numpy(dtype=np.float64),
        work["LAT"].to_numpy(dtype=np.float64),
        work["LON"].to_numpy(dtype=np.float64),
    )
    work["prediction_error"] = np.nan_to_num(pred_err, nan=0.0, posinf=0.0, neginf=0.0)
    return work


class ScalerWrapper:
    """Manages StandardScaler loading/saving and safe feature transformation."""

    def __init__(self, scaler: Optional[StandardScaler] = None, source: str = "unfitted") -> None:
        self.scaler = scaler
        self.source = source

    @classmethod
    def load(cls, path: Path) -> "ScalerWrapper":
        if not path.is_file():
            raise FileNotFoundError(f"Scaler artifact not found: {path}")
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            scaler = StandardScaler()
            scaler.mean_ = np.array(payload["mean"], dtype=np.float64)
            scaler.scale_ = np.array(payload["scale"], dtype=np.float64)
            scaler.var_ = scaler.scale_ ** 2
            scaler.n_features_in_ = len(scaler.mean_)
            return cls(scaler=scaler, source=f"json:{path.name}")
        scaler = joblib.load(path)
        if not isinstance(scaler, StandardScaler):
            raise ValueError(f"Expected StandardScaler in {path}, got {type(scaler).__name__}")
        return cls(scaler=scaler, source=f"joblib:{path.name}")

    def save(self, path: Path) -> None:
        if self.scaler is None:
            raise ValueError("Cannot save an unfitted scaler.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, path)

    def fit(self, X: np.ndarray) -> "ScalerWrapper":
        scaler = StandardScaler()
        scaler.fit(X)
        self.scaler = scaler
        self.source = "fitted_on_batch"
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            raise ValueError("Scaler is not loaded or fitted.")
        if X.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Expected {len(FEATURE_COLUMNS)} features for scaling, got {X.shape[1]}"
            )
        scaled = self.scaler.transform(X)
        return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class SequenceMetadata:
    """Metadata attached to a single sliding-window sequence."""

    vessel_id: str
    timestamp: str
    lat: float
    lon: float
    sog: float
    cog: float
    heading: float
    window_start_index: int
    window_end_index: int
    label: Optional[str] = None


@dataclass
class SequenceBatch:
    """Preprocessed 3D tensor and per-sequence vessel metadata."""

    sequences: np.ndarray
    metadata: List[SequenceMetadata]
    skipped_vessels: Dict[str, int] = field(default_factory=dict)
    scaler_source: str = "none"
    warnings: List[str] = field(default_factory=list)


def build_vessel_sequences(
    df: pd.DataFrame,
    *,
    scaler: Optional[ScalerWrapper] = None,
    seq_length: int = 10,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    pad_short_vessels: bool = False,
) -> SequenceBatch:
    """Create (N, seq_length, num_features) sequences grouped independently by MMSI."""
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}")

    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing engineered feature columns: {', '.join(missing)}")

    work = df.sort_values(by=["MMSI", "BaseDateTime"]).reset_index(drop=True)
    X_raw = (
        work[list(feature_columns)]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    warnings: List[str] = []
    if scaler is not None and scaler.scaler is not None:
        X_matrix = scaler.transform(X_raw)
        scaler_source = scaler.source
    else:
        X_matrix = X_raw
        scaler_source = "unscaled_raw"
        warnings.append(
            "No fitted StandardScaler loaded; passing unscaled float32 features."
        )

    sequences: List[np.ndarray] = []
    metadata: List[SequenceMetadata] = []
    skipped_vessels: Dict[str, int] = {}

    for vessel_id, group in work.groupby("MMSI", sort=False):
        indices = group.index.to_numpy()
        count = len(indices)

        if count < seq_length:
            if not pad_short_vessels:
                skipped_vessels[str(vessel_id)] = count
                continue
            # Edge-pad with the earliest available observation when explicitly requested
            pad_len = seq_length - count
            vessel_feats = X_matrix[indices]
            pad_rows = np.repeat(vessel_feats[:1], pad_len, axis=0)
            window = np.vstack([pad_rows, vessel_feats])
            last_row = group.iloc[-1]
            sequences.append(window)
            metadata.append(
                SequenceMetadata(
                    vessel_id=str(vessel_id),
                    timestamp=pd.Timestamp(last_row["BaseDateTime"]).isoformat(),
                    lat=float(last_row["LAT"]),
                    lon=float(last_row["LON"]),
                    sog=float(last_row["SOG"]),
                    cog=float(last_row["COG"]),
                    heading=float(last_row["Heading"]),
                    window_start_index=int(indices[0]),
                    window_end_index=int(indices[-1]),
                    label=str(last_row["Label"]) if "Label" in group.columns else None,
                )
            )
            continue

        for start in range(count - seq_length + 1):
            end = start + seq_length
            win_indices = indices[start:end]
            last_row = work.iloc[win_indices[-1]]
            sequences.append(X_matrix[win_indices])
            metadata.append(
                SequenceMetadata(
                    vessel_id=str(vessel_id),
                    timestamp=pd.Timestamp(last_row["BaseDateTime"]).isoformat(),
                    lat=float(last_row["LAT"]),
                    lon=float(last_row["LON"]),
                    sog=float(last_row["SOG"]),
                    cog=float(last_row["COG"]),
                    heading=float(last_row["Heading"]),
                    window_start_index=int(win_indices[0]),
                    window_end_index=int(win_indices[-1]),
                    label=str(last_row["Label"]) if "Label" in work.columns else None,
                )
            )

    if skipped_vessels:
        warnings.append(
            f"Skipped {len(skipped_vessels)} vessels with fewer than {seq_length} observations."
        )

    if sequences:
        seq_array = np.asarray(sequences, dtype=np.float32)
    else:
        seq_array = np.empty((0, seq_length, len(feature_columns)), dtype=np.float32)

    return SequenceBatch(
        sequences=seq_array,
        metadata=metadata,
        skipped_vessels=skipped_vessels,
        scaler_source=scaler_source,
        warnings=warnings,
    )
