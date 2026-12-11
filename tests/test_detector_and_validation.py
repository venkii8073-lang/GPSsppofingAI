"""Tests for GRU model loading, shape/feature validation, and AIS input checks."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest

from gps_spoofing.detector import (
    GRUDetector,
    InvalidInputError,
    ModelLoadError,
    TensorFlowRuntimeError,
    TensorFlowRuntimeStatus,
    discover_model_path,
    inspect_h5_file,
)
from gps_spoofing.preprocessing import (
    FEATURE_COLUMNS,
    ScalerWrapper,
    build_vessel_sequences,
    engineer_features,
)
from gps_spoofing.validation import AISValidationError, validate_ais_dataframe
from tests.conftest import MockKerasGRUModel


def test_discover_model_path_finds_existing_file(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    target = models_dir / "gru_spoofing_detector.h5"
    target.write_bytes(b"placeholder")

    found = discover_model_path(project_root=tmp_path)
    assert found == target.resolve()


def test_invalid_model_path_raises_model_load_error(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent_model.h5"
    with pytest.raises(ModelLoadError, match="was not found"):
        discover_model_path(explicit_path=missing, project_root=tmp_path)

    detector = GRUDetector(model_path=missing, project_root=tmp_path)
    with pytest.raises(ModelLoadError):
        detector.load()


def test_inspect_h5_file_reads_keras_config(tmp_path: Path) -> None:
    h5_path = tmp_path / "gru_spoofing_detector.h5"
    config = {
        "class_name": "Sequential",
        "config": {
            "layers": [
                {
                    "class_name": "GRU",
                    "config": {
                        "name": "gru",
                        "batch_input_shape": [None, 10, 21],
                        "units": 64,
                    },
                }
            ]
        },
    }
    with h5py.File(h5_path, "w") as f:
        f.attrs["model_config"] = json.dumps(config).encode("utf-8")
        f.attrs["keras_version"] = "3.0.0"
        f.attrs["backend"] = "tensorflow"

    info = inspect_h5_file(h5_path)
    assert info["has_model_config"] is True
    assert info["layers"][0]["class_name"] == "GRU"
    assert info["layers"][0]["batch_input_shape"] == [None, 10, 21]


def test_tensorflow_dll_block_raises_clear_runtime_error(tmp_path: Path) -> None:
    model_file = tmp_path / "gru_spoofing_detector.h5"
    model_file.write_bytes(b"stub")
    detector = GRUDetector(model_path=model_file, project_root=tmp_path)

    blocked_status = TensorFlowRuntimeStatus(
        available=False,
        tf_version=None,
        keras_version=None,
        error_type="ImportError",
        error_message="[WinError 4551] An Application Control policy has blocked this file",
        blocked_by_app_control=True,
    )
    with patch("gps_spoofing.detector.check_tensorflow_runtime", return_value=blocked_status):
        with pytest.raises(TensorFlowRuntimeError, match="Smart App Control"):
            detector.load()


def test_model_loading_via_mock_tf_validates_architecture(tmp_path: Path) -> None:
    model_file = tmp_path / "gru_spoofing_detector.h5"
    model_file.write_bytes(b"stub")
    detector = GRUDetector(model_path=model_file, project_root=tmp_path)

    ok_status = TensorFlowRuntimeStatus(
        available=True,
        tf_version="2.18.0",
        keras_version="3.8.0",
        error_type=None,
        error_message=None,
        blocked_by_app_control=False,
    )
    mock_model = MockKerasGRUModel()

    fake_tf = type(
        "FakeTF",
        (),
        {
            "keras": type(
                "FakeKeras",
                (),
                {"models": type("FakeModels", (), {"load_model": staticmethod(lambda p, compile=False: mock_model)})},
            )
        },
    )

    with patch("gps_spoofing.detector.check_tensorflow_runtime", return_value=ok_status), patch.dict(
        "sys.modules", {"tensorflow": fake_tf}
    ):
        info = detector.load()
        assert info.input_shape == (None, 10, 21)
        assert info.output_shape == (None, 1)
        assert info.total_params == 10193


def test_invalid_input_dimensions_raise_error(mock_gru_model: MockKerasGRUModel) -> None:
    detector = GRUDetector(model=mock_gru_model)

    with pytest.raises(InvalidInputError, match="Expected 3D input"):
        detector.predict_probabilities(np.zeros((10, 21), dtype=np.float32))

    with pytest.raises(InvalidInputError, match="empty"):
        detector.predict_probabilities(np.zeros((0, 10, 21), dtype=np.float32))

    with pytest.raises(InvalidInputError, match="Invalid sequence length"):
        detector.predict_probabilities(np.zeros((2, 8, 21), dtype=np.float32))


def test_incorrect_feature_count_raises_error(mock_gru_model: MockKerasGRUModel) -> None:
    detector = GRUDetector(model=mock_gru_model)
    with pytest.raises(InvalidInputError, match="Invalid feature count"):
        detector.predict_probabilities(np.zeros((2, 10, 15), dtype=np.float32))

    scaler = ScalerWrapper().fit(np.zeros((5, 21), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected 21 features"):
        scaler.transform(np.zeros((5, 19), dtype=np.float32))


def test_prediction_probability_validation_rejects_invalid_values() -> None:
    nan_model = MockKerasGRUModel(probs=np.array([[np.nan]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        GRUDetector(model=nan_model).predict_probabilities(np.zeros((1, 10, 21), dtype=np.float32))

    out_of_range = MockKerasGRUModel(probs=np.array([[1.25]], dtype=np.float32))
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        GRUDetector(model=out_of_range).predict_probabilities(np.zeros((1, 10, 21), dtype=np.float32))

    negative_prob = MockKerasGRUModel(probs=np.array([[-0.01]], dtype=np.float32))
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        GRUDetector(model=negative_prob).predict_probabilities(np.zeros((1, 10, 21), dtype=np.float32))


def test_missing_and_invalid_ais_values_handling() -> None:
    # Missing required column
    bad_df = pd.DataFrame({"MMSI": [123], "LAT": [35.0]})
    with pytest.raises(AISValidationError, match="Missing required AIS columns"):
        validate_ais_dataframe(bad_df)

    # Mixed valid + invalid coordinates + missing SOG/Heading + duplicates
    df = pd.DataFrame(
        [
            {"MMSI": "100", "BaseDateTime": "2020-01-01 00:00:00", "LAT": 95.0, "LON": -70.0, "SOG": 5.0, "COG": 90.0, "Heading": 90.0},
            {"MMSI": "100", "BaseDateTime": "2020-01-01 00:00:10", "LAT": 35.0, "LON": -70.0, "SOG": np.nan, "COG": 90.0, "Heading": np.nan},
            {"MMSI": "100", "BaseDateTime": "2020-01-01 00:00:10", "LAT": 35.1, "LON": -70.1, "SOG": 6.0, "COG": 95.0, "Heading": 95.0},
        ]
    )
    cleaned, report = validate_ais_dataframe(df)
    assert report.dropped_rows == 1
    assert report.duplicate_rows_removed == 1
    assert report.valid_rows == 1
    assert cleaned.iloc[0]["LAT"] == pytest.approx(35.1)

    engineered = engineer_features(cleaned)
    assert all(col in engineered.columns for col in FEATURE_COLUMNS)
    assert len(FEATURE_COLUMNS) == 21
    batch = build_vessel_sequences(engineered, seq_length=10, pad_short_vessels=True)
    assert batch.sequences.shape == (1, 10, 21)
