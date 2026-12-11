"""Shared pytest fixtures and mock Keras model helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class MockKerasGRUModel:
    """Lightweight mock matching Keras Sequential GRU model interface."""

    def __init__(
        self,
        *,
        probs: np.ndarray | None = None,
        input_shape: tuple = (None, 10, 21),
        output_shape: tuple = (None, 1),
    ) -> None:
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.layers = [type("L", (), {"name": "gru"})(), type("L", (), {"name": "dense"})()]
        self._probs = probs
        self.calls = 0

    def count_params(self) -> int:
        return 10193

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.calls += 1
        if self._probs is not None:
            return self._probs
        return np.full((len(x), 1), 0.15, dtype=np.float32)


@pytest.fixture
def mock_gru_model() -> MockKerasGRUModel:
    return MockKerasGRUModel()
