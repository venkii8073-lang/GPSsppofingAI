"""AIS data schema, range, and missing-value validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd

REQUIRED_BASE_COLUMNS = ("MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading")

ENGINEERED_COLUMNS = (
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


class AISValidationError(ValueError):
    """Raised when AIS input data fails structural or domain validation."""


@dataclass
class ValidationReport:
    """Summary of AIS dataset validation and cleaning."""

    total_rows: int
    valid_rows: int
    dropped_rows: int
    missing_values_filled: int
    duplicate_rows_removed: int
    unique_vessels: int
    has_engineered_features: bool
    has_labels: bool
    warnings: List[str] = field(default_factory=list)


def validate_ais_dataframe(
    df: pd.DataFrame,
    *,
    drop_invalid_rows: bool = True,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Validate and normalize an AIS DataFrame before feature engineering.

    Checks required columns, parses timestamps, validates coordinate/speed ranges,
    replaces infinite values, removes duplicate vessel timestamps, and returns a
    cleaned copy alongside a ValidationReport.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise AISValidationError("AIS input must be a pandas DataFrame.")
    if df.empty:
        raise AISValidationError("AIS dataset is empty (0 rows).")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    # Normalize common column aliases cleanly without mutating meaning
    if "MMSI" not in cleaned.columns and "Vessel_ID" in cleaned.columns:
        cleaned["MMSI"] = cleaned["Vessel_ID"]
    if "speed_ma" not in cleaned.columns and "speed_calc_ma" in cleaned.columns:
        cleaned["speed_ma"] = cleaned["speed_calc_ma"]

    missing_cols = [col for col in REQUIRED_BASE_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        raise AISValidationError(
            f"Missing required AIS columns: {', '.join(missing_cols)}"
        )

    total_rows = len(cleaned)
    warnings: List[str] = []

    # Parse timestamps and numeric coordinates
    cleaned["BaseDateTime"] = pd.to_datetime(cleaned["BaseDateTime"], errors="coerce")
    numeric_cols = ["LAT", "LON", "SOG", "COG", "Heading"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)

    invalid_mask = (
        cleaned["MMSI"].isna()
        | cleaned["BaseDateTime"].isna()
        | cleaned["LAT"].isna()
        | cleaned["LON"].isna()
        | ~cleaned["LAT"].between(-90.0, 90.0, inclusive="both")
        | ~cleaned["LON"].between(-180.0, 180.0, inclusive="both")
        | (cleaned["SOG"] < 0.0)
    )

    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        if not drop_invalid_rows:
            raise AISValidationError(
                f"Found {invalid_count} invalid AIS rows (bad coordinates, timestamps, or negative SOG)."
            )
        cleaned = cleaned.loc[~invalid_mask].copy()
        warnings.append(
            f"Dropped {invalid_count} invalid AIS rows (missing/out-of-range LAT, LON, SOG, MMSI, or BaseDateTime)."
        )

    if cleaned.empty:
        raise AISValidationError("No valid AIS rows remain after validation.")

    # Fill missing SOG/COG/Heading if any non-critical nulls remain
    filled_count = 0
    for col, default in (("SOG", 0.0), ("COG", 0.0), ("Heading", 511.0)):
        nulls = int(cleaned[col].isna().sum())
        if nulls > 0:
            cleaned[col] = cleaned[col].fillna(default)
            filled_count += nulls
            warnings.append(f"Filled {nulls} missing '{col}' values with {default}.")

    # Normalize MMSI string/int representation and deduplicate
    cleaned["MMSI"] = cleaned["MMSI"].astype(str).str.strip()
    before_dedup = len(cleaned)
    cleaned.sort_values(by=["MMSI", "BaseDateTime"], inplace=True)
    cleaned.drop_duplicates(subset=["MMSI", "BaseDateTime"], keep="last", inplace=True)
    dedup_removed = before_dedup - len(cleaned)
    if dedup_removed > 0:
        warnings.append(f"Removed {dedup_removed} duplicate (MMSI, BaseDateTime) rows.")

    cleaned.reset_index(drop=True, inplace=True)

    has_engineered = all(col in cleaned.columns for col in ENGINEERED_COLUMNS)
    has_labels = "Label" in cleaned.columns

    report = ValidationReport(
        total_rows=total_rows,
        valid_rows=len(cleaned),
        dropped_rows=invalid_count,
        missing_values_filled=filled_count,
        duplicate_rows_removed=dedup_removed,
        unique_vessels=int(cleaned["MMSI"].nunique()),
        has_engineered_features=has_engineered,
        has_labels=has_labels,
        warnings=warnings,
    )
    return cleaned, report
