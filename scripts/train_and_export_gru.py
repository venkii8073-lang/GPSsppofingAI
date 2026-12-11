"""Reproducible GRU training and artifact export script for WSL2 Ubuntu / Google Colab.

Matches the GRU architecture and 21 features defined in
`Jyputer notebook/Train_Advanced_Models_.ipynb`, while fixing train/val/test
StandardScaler leakage (fitting the scaler strictly on the training split) and
exporting both `models/gru_spoofing_detector.h5` and `models/scaler.joblib`.

Run in a supported TensorFlow runtime (WSL2 Ubuntu or Google Colab):
    python scripts/train_and_export_gru.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gps_spoofing.detector import check_tensorflow_runtime  # noqa: E402
from gps_spoofing.preprocessing import FEATURE_COLUMNS, ScalerWrapper, engineer_features  # noqa: E402


def create_sequences(
    X: np.ndarray, y: np.ndarray, seq_length: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i : i + seq_length])
        y_seq.append(1 if np.any(y[i : i + seq_length] == 1) else 0)
    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.int64)


def main() -> int:
    rt = check_tensorflow_runtime()
    if not rt.available:
        print(
            f"[ERROR] TensorFlow runtime unavailable ({rt.error_type}): {rt.error_message}",
            file=sys.stderr,
        )
        return 1

    import tensorflow as tf  # type: ignore
    from imblearn.over_sampling import RandomOverSampler  # type: ignore

    data_path = PROJECT_ROOT / "Data" / "gps_spoofing data.csv"
    if not data_path.is_file():
        print(f"[ERROR] Training dataset not found: {data_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(data_path)
    df = engineer_features(df, recompute_kinematics=False)
    X_raw = df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y_raw = np.where(df["Label"] == "Spoofed", 1, 0)

    train_size = int(0.7 * len(X_raw))
    val_size = int(0.15 * len(X_raw))

    scaler = ScalerWrapper().fit(X_raw[:train_size])
    X_scaled = scaler.transform(X_raw)

    X_train_seq, y_train_seq = create_sequences(X_scaled[:train_size], y_raw[:train_size], 10)
    X_val_seq, y_val_seq = create_sequences(
        X_scaled[train_size : train_size + val_size],
        y_raw[train_size : train_size + val_size],
        10,
    )
    X_test_seq, y_test_seq = create_sequences(
        X_scaled[train_size + val_size :], y_raw[train_size + val_size :], 10
    )

    n_majority = int(np.sum(y_train_seq == 0))
    n_minority = int(np.sum(y_train_seq == 1))
    if n_minority < n_majority:
        X_flat = X_train_seq.reshape(len(X_train_seq), -1)
        ros = RandomOverSampler(
            sampling_strategy={0: n_majority, 1: n_majority}, random_state=42
        )
        X_res, y_res = ros.fit_resample(X_flat, y_train_seq)
        X_train_res = X_res.reshape(-1, 10, len(FEATURE_COLUMNS))
    else:
        X_train_res, y_res = X_train_seq, y_train_seq

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_res), y=y_res
    )
    class_weights_dict = dict(enumerate(class_weights))

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(10, len(FEATURE_COLUMNS))),
            tf.keras.layers.GRU(64, return_sequences=False),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    model.fit(
        X_train_res,
        y_res,
        validation_data=(X_val_seq, y_val_seq),
        epochs=50,
        batch_size=32,
        class_weight=class_weights_dict,
        callbacks=[early_stop],
        verbose=2,
    )

    y_test_pred = (model.predict(X_test_seq, verbose=0) >= 0.5).astype(int)
    print("Test Confusion Matrix:\n", confusion_matrix(y_test_seq, y_test_pred))
    print("Test Classification Report:\n", classification_report(y_test_seq, y_test_pred))

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_out = models_dir / "gru_spoofing_detector.h5"
    scaler_out = models_dir / "scaler.joblib"
    scaler_json = models_dir / "scaler_params.json"

    model.save(str(model_out))
    scaler.save(scaler_out)
    scaler_json.write_text(
        json.dumps(
            {
                "features": list(FEATURE_COLUMNS),
                "mean": scaler.scaler.mean_.tolist(),
                "scale": scaler.scaler.scale_.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved model to: {model_out}")
    print(f"Saved scaler to: {scaler_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
