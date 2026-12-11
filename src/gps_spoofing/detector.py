"""GRU model discovery, loading, HDF5 inspection, and inference validation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

logger = logging.getLogger("gps_spoofing.detector")


class TensorFlowRuntimeError(RuntimeError):
    """Raised when TensorFlow native runtime cannot be imported or initialized."""


class ModelLoadError(RuntimeError):
    """Raised when the GRU .h5 model cannot be discovered, loaded, or validated."""


class InvalidInputError(ValueError):
    """Raised when input tensor dimensions, feature counts, or values are invalid."""


@dataclass(frozen=True)
class TensorFlowRuntimeStatus:
    """Diagnostic status of the TensorFlow runtime."""

    available: bool
    tf_version: Optional[str]
    keras_version: Optional[str]
    error_type: Optional[str]
    error_message: Optional[str]
    blocked_by_app_control: bool


@dataclass(frozen=True)
class ModelInfo:
    """Inspected architecture and shape metadata for a loaded or HDF5-inspected model."""

    model_path: Optional[Path]
    input_shape: Tuple[Optional[int], ...]
    output_shape: Tuple[Optional[int], ...]
    layer_names: List[str] = field(default_factory=list)
    total_params: Optional[int] = None
    backend: str = "tensorflow.keras"


def check_tensorflow_runtime() -> TensorFlowRuntimeStatus:
    """Safely test whether TensorFlow native runtime can be imported."""
    try:
        import tensorflow as tf  # type: ignore

        keras_ver = getattr(getattr(tf, "keras", None), "__version__", None)
        return TensorFlowRuntimeStatus(
            available=True,
            tf_version=getattr(tf, "__version__", "unknown"),
            keras_version=keras_ver,
            error_type=None,
            error_message=None,
            blocked_by_app_control=False,
        )
    except Exception as exc:  # noqa: BLE001 - intentional boundary for native DLL failures
        msg = str(exc)
        blocked = (
            "4551" in msg
            or "Application Control" in msg
            or "_pywrap_tensorflow" in msg
        )
        return TensorFlowRuntimeStatus(
            available=False,
            tf_version=None,
            keras_version=None,
            error_type=type(exc).__name__,
            error_message=msg,
            blocked_by_app_control=blocked,
        )


def discover_model_path(
    explicit_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Path:
    """Locate gru_spoofing_detector.h5 across standard project paths."""
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))

    root = project_root or Path.cwd()
    candidates.extend(
        [
            root / "models" / "gru_spoofing_detector.h5",
            root / "gru_spoofing_detector.h5",
            root / "Jyputer notebook" / "gru_spoofing_detector.h5",
        ]
    )

    seen = set()
    unique_candidates: List[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(resolved)
            if resolved.is_file():
                return resolved

    searched = ", ".join(str(p) for p in unique_candidates)
    raise ModelLoadError(
        f"GRU model file 'gru_spoofing_detector.h5' was not found. Searched: {searched}"
    )


def inspect_h5_file(model_path: Path) -> Dict[str, Any]:
    """Inspect Keras .h5 model metadata using h5py without requiring TensorFlow DLLs."""
    if not model_path.is_file():
        raise ModelLoadError(f"Model file does not exist: {model_path}")

    try:
        with h5py.File(model_path, "r") as handle:
            raw_config = handle.attrs.get("model_config")
            if raw_config is None:
                return {
                    "path": str(model_path),
                    "has_model_config": False,
                    "keys": list(handle.keys()),
                }
            if isinstance(raw_config, bytes):
                raw_config = raw_config.decode("utf-8")
            parsed = json.loads(raw_config)
            layers = parsed.get("config", {}).get("layers", [])
            layer_summaries = [
                {
                    "class_name": layer.get("class_name"),
                    "name": layer.get("config", {}).get("name"),
                    "batch_input_shape": layer.get("config", {}).get("batch_input_shape"),
                    "units": layer.get("config", {}).get("units"),
                    "activation": layer.get("config", {}).get("activation"),
                }
                for layer in layers
            ]
            return {
                "path": str(model_path),
                "has_model_config": True,
                "keras_version": str(handle.attrs.get("keras_version", "unknown")),
                "backend": str(handle.attrs.get("backend", "unknown")),
                "layers": layer_summaries,
            }
    except OSError as exc:
        raise ModelLoadError(f"Failed to read HDF5 model file '{model_path}': {exc}") from exc


class GRUDetector:
    """Loads the trained GRU .h5 model, validates shapes, and runs real inference."""

    def __init__(
        self,
        *,
        model_path: Optional[Path] = None,
        project_root: Optional[Path] = None,
        expected_seq_length: int = 10,
        expected_num_features: int = 21,
        model: Optional[Any] = None,
    ) -> None:
        self.explicit_model_path = Path(model_path) if model_path else None
        self.project_root = project_root
        self.expected_seq_length = expected_seq_length
        self.expected_num_features = expected_num_features
        self._model = model
        self._model_info: Optional[ModelInfo] = None

        if self._model is not None:
            self._model_info = self._validate_loaded_model(self._model, None)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_info(self) -> Optional[ModelInfo]:
        return self._model_info

    def load(self) -> ModelInfo:
        """Verify TensorFlow runtime, locate model file, load it, and validate shapes."""
        if self._model is not None and self._model_info is not None:
            return self._model_info

        resolved_path = discover_model_path(self.explicit_model_path, self.project_root)
        runtime = check_tensorflow_runtime()
        if not runtime.available:
            hint = (
                "Windows Application Control / Smart App Control blocked TensorFlow's "
                "native DLL (_pywrap_tensorflow_common.dll). Use WSL2 Ubuntu or Google Colab "
                "to run native TensorFlow inference."
                if runtime.blocked_by_app_control
                else "Verify TensorFlow installation and Python version compatibility (3.10-3.12)."
            )
            raise TensorFlowRuntimeError(
                f"Cannot load TensorFlow runtime ({runtime.error_type}): {runtime.error_message}. {hint}"
            )

        import tensorflow as tf  # type: ignore

        try:
            loaded = tf.keras.models.load_model(str(resolved_path), compile=False)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load Keras GRU model from '{resolved_path}': {exc}"
            ) from exc

        self._model = loaded
        self._model_info = self._validate_loaded_model(loaded, resolved_path)
        logger.info(
            "Loaded GRU model from %s (input=%s, output=%s)",
            resolved_path,
            self._model_info.input_shape,
            self._model_info.output_shape,
        )
        return self._model_info

    def _validate_loaded_model(
        self, model: Any, model_path: Optional[Path]
    ) -> ModelInfo:
        input_shape = tuple(getattr(model, "input_shape", ()) or ())
        output_shape = tuple(getattr(model, "output_shape", ()) or ())

        if len(input_shape) != 3:
            raise ModelLoadError(
                f"Expected 3D GRU input_shape (None, {self.expected_seq_length}, "
                f"{self.expected_num_features}), got {input_shape}"
            )
        if input_shape[1] not in (None, self.expected_seq_length):
            raise ModelLoadError(
                f"Model sequence length mismatch: expected {self.expected_seq_length}, "
                f"got {input_shape[1]}"
            )
        if input_shape[2] not in (None, self.expected_num_features):
            raise ModelLoadError(
                f"Model feature count mismatch: expected {self.expected_num_features}, "
                f"got {input_shape[2]}"
            )

        if len(output_shape) != 2 or output_shape[1] not in (None, 1):
            raise ModelLoadError(
                f"Expected binary probability output_shape (None, 1), got {output_shape}"
            )

        layers = [getattr(layer, "name", str(layer)) for layer in getattr(model, "layers", [])]
        total_params = None
        if hasattr(model, "count_params"):
            try:
                total_params = int(model.count_params())
            except Exception:
                total_params = None

        return ModelInfo(
            model_path=model_path,
            input_shape=input_shape,
            output_shape=output_shape,
            layer_names=layers,
            total_params=total_params,
        )

    def validate_sequence_array(self, X: np.ndarray) -> np.ndarray:
        """Validate 3D sequence tensor dimensions, feature count, and finiteness."""
        if not isinstance(X, np.ndarray):
            X = np.asarray(X, dtype=np.float32)

        if X.ndim != 3:
            raise InvalidInputError(
                f"Expected 3D input array (batch, {self.expected_seq_length}, "
                f"{self.expected_num_features}), got shape {X.shape} ({X.ndim}D)."
            )
        if X.shape[0] == 0:
            raise InvalidInputError("Input sequence batch is empty (0 sequences).")
        if X.shape[1] != self.expected_seq_length:
            raise InvalidInputError(
                f"Invalid sequence length: expected {self.expected_seq_length}, got {X.shape[1]}."
            )
        if X.shape[2] != self.expected_num_features:
            raise InvalidInputError(
                f"Invalid feature count: expected {self.expected_num_features}, got {X.shape[2]}."
            )
        if not np.all(np.isfinite(X)):
            raise InvalidInputError("Input sequence array contains NaN or Inf values.")

        return X.astype(np.float32, copy=False)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        """Run GRU inference and validate returned probabilities in [0, 1]."""
        if self._model is None:
            self.load()

        validated = self.validate_sequence_array(X)
        raw_preds = self._model.predict(validated, verbose=0)
        preds = np.asarray(raw_preds, dtype=np.float64)

        if preds.ndim == 2 and preds.shape[1] == 1:
            probs = preds[:, 0]
        elif preds.ndim == 1:
            probs = preds
        else:
            raise ModelLoadError(
                f"Unexpected model prediction shape {preds.shape}; expected (N, 1) or (N,)."
            )

        if len(probs) != validated.shape[0]:
            raise ModelLoadError(
                f"Prediction count mismatch: got {len(probs)} outputs for {validated.shape[0]} inputs."
            )
        if not np.all(np.isfinite(probs)):
            raise ValueError("Model returned non-finite spoofing probability (NaN/Inf).")
        if np.any((probs < 0.0) | (probs > 1.0)):
            raise ValueError(
                f"Model probabilities out of [0, 1] range: min={probs.min():.4f}, max={probs.max():.4f}"
            )

        return probs
