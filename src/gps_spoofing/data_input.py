"""AIS CSV input loading and clearly labeled synthetic demonstration generator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd

DATA_SOURCE_REAL = "real_ais"
DATA_SOURCE_SYNTHETIC = "synthetic_demo"
DATA_SOURCE_BENCHMARK = "labeled_benchmark"


@dataclass
class LoadedAISDataset:
    """Container for loaded AIS observations with explicit provenance."""

    dataframe: pd.DataFrame
    data_source: str
    source_name: str
    is_synthetic: bool


def load_ais_csv(
    source: Union[str, Path, IO[bytes], IO[str]],
    *,
    data_source: str = DATA_SOURCE_REAL,
    source_name: str = "uploaded_csv",
) -> LoadedAISDataset:
    """Load an AIS CSV from a file path or uploaded file-like buffer."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"AIS CSV file not found: {path}")
        df = pd.read_csv(path)
        resolved_name = path.name
    else:
        df = pd.read_csv(source)
        resolved_name = getattr(source, "name", source_name)

    is_synthetic = data_source == DATA_SOURCE_SYNTHETIC
    return LoadedAISDataset(
        dataframe=df,
        data_source=data_source,
        source_name=str(resolved_name),
        is_synthetic=is_synthetic,
    )


def generate_synthetic_demo_ais(
    *,
    num_normal_vessels: int = 2,
    num_spoofed_vessels: int = 2,
    steps_per_vessel: int = 15,
    seed: int = 42,
) -> LoadedAISDataset:
    """Generate clearly labeled synthetic AIS tracks for pipeline demonstration.

    NEVER represent this data as real vessel observations.
    """
    if steps_per_vessel < 10:
        raise ValueError("steps_per_vessel must be >= 10 to form at least one GRU sequence.")

    rng = np.random.default_rng(seed)
    base_time = datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows = []

    # Normal vessels: smooth coastal trajectory
    for v_idx in range(num_normal_vessels):
        mmsi = f"DEMO_NORMAL_{100 + v_idx}"
        lat = float(rng.uniform(25.0, 48.0))
        lon = float(rng.uniform(-125.0, -70.0))
        sog = float(rng.uniform(5.0, 14.0))
        cog = float(rng.uniform(40.0, 220.0))
        for step in range(steps_per_vessel):
            lat += 0.0005 * np.cos(np.radians(cog)) + float(rng.normal(0.0, 0.00005))
            lon += 0.0005 * np.sin(np.radians(cog)) + float(rng.normal(0.0, 0.00005))
            rows.append(
                {
                    "MMSI": mmsi,
                    "BaseDateTime": (base_time + timedelta(seconds=step * 15)).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "LAT": round(lat, 6),
                    "LON": round(lon, 6),
                    "SOG": round(max(0.0, sog + float(rng.normal(0.0, 0.1))), 2),
                    "COG": round((cog + float(rng.normal(0.0, 1.0))) % 360.0, 1),
                    "Heading": round((cog + float(rng.normal(0.0, 1.0))) % 360.0, 1),
                    "DataSourceTag": DATA_SOURCE_SYNTHETIC,
                }
            )

    # Synthetic spoofed demo vessels: location jump + erratic heading/speed spikes
    for v_idx in range(num_spoofed_vessels):
        mmsi = f"DEMO_SPOOFED_{200 + v_idx}"
        lat = float(rng.uniform(25.0, 48.0))
        lon = float(rng.uniform(-125.0, -70.0))
        for step in range(steps_per_vessel):
            if step >= 5:
                lat += float(rng.uniform(0.5, 1.5))
                lon += float(rng.uniform(-1.5, -0.5))
                sog = float(rng.uniform(25.0, 55.0))
                cog = float(rng.uniform(0.0, 360.0))
            else:
                lat += 0.0004
                lon += 0.0004
                sog = 8.0
                cog = 90.0
            rows.append(
                {
                    "MMSI": mmsi,
                    "BaseDateTime": (base_time + timedelta(seconds=step * 15)).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "LAT": round(float(np.clip(lat, -89.9, 89.9)), 6),
                    "LON": round(float(np.clip(lon, -179.9, 179.9)), 6),
                    "SOG": round(sog, 2),
                    "COG": round(cog, 1),
                    "Heading": round((cog + 45.0) % 360.0, 1),
                    "DataSourceTag": DATA_SOURCE_SYNTHETIC,
                }
            )

    return LoadedAISDataset(
        dataframe=pd.DataFrame(rows),
        data_source=DATA_SOURCE_SYNTHETIC,
        source_name="synthetic_demo_generator",
        is_synthetic=True,
    )
