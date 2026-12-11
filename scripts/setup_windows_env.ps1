# Windows PowerShell setup helper for Jupyter kernel and local non-TF tooling
# Run in PowerShell from the project root:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_env.ps1

$ErrorActionPreference = "Stop"
$PythonExe = "C:\Users\VENKATESH\anaconda3\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Anaconda Python not found at $PythonExe"
}

Write-Output "=== Python & pip check ==="
& $PythonExe --version
& $PythonExe -m pip --version

Write-Output "=== Installing lightweight config/test dependencies ==="
& $PythonExe -m pip install --quiet python-dotenv joblib pytest streamlit

Write-Output "=== Registering Jupyter kernel ==="
& $PythonExe -m ipykernel install --user --name gps-spoofing-win --display-name "Python (GPS Spoofing Anaconda)"

Write-Output "=== Testing TensorFlow DLL runtime ==="
& $PythonExe -c "import tensorflow as tf; print('TensorFlow OK:', tf.__version__)"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "TensorFlow native runtime cannot load on this Windows environment (likely Smart App Control WinError 4551). Use WSL2 Ubuntu (scripts/setup_wsl.sh) or Google Colab for TensorFlow execution."
}
