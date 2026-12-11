#!/usr/bin/env bash
set -euo pipefail

# Setup script for WSL2 Ubuntu (recommended local TensorFlow runtime on Windows 11)
# Run inside WSL2 Ubuntu from the project root:
#   cd /mnt/c/Users/VENKATESH/OneDrive/Project/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main
#   bash scripts/setup_wsl.sh

echo "=== Updating apt packages and checking Python 3.11/3.12 ==="
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip

PYTHON_BIN="python3"
if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
elif command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
fi

echo "Using Python: $($PYTHON_BIN --version)"

if [ ! -d ".venv_wsl" ]; then
    "$PYTHON_BIN" -m venv .venv_wsl
fi

# shellcheck disable=SC1091
source .venv_wsl/bin/activate

python -m pip install --upgrade pip wheel setuptools
python -m pip install -r requirements.txt

echo "=== Registering Jupyter kernel ==="
python -m ipykernel install --user --name gps-spoofing-wsl --display-name "Python (GPS Spoofing WSL2)"

echo "=== Verifying TensorFlow native runtime ==="
python -c "import tensorflow as tf; print('TensorFlow OK:', tf.__version__, 'Keras:', tf.keras.__version__)"

echo "=== Setup complete! Activate with: source .venv_wsl/bin/activate ==="
