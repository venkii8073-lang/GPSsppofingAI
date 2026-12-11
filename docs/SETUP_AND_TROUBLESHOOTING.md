# Complete Setup, Deployment, and Troubleshooting Guide

## 1. Python & TensorFlow Compatibility Matrix

| Runtime | Recommended Python | TensorFlow | Notes |
|---|---|---|---|
| **WSL2 Ubuntu 22.04 / 24.04** | Python 3.10 – 3.12 | `tensorflow>=2.16,<2.20` | Recommended local runtime on Windows 11 (bypasses Windows DLL Code Integrity block safely). |
| **Google Colab** | Colab Python 3.10 – 3.12 | Preinstalled TF 2.x | Best cloud fallback for training and `.h5` inference. |
| **Windows 11 Native (Anaconda)** | Python 3.10 – 3.12 (currently `3.14.6`) | Blocked if Smart App Control is ON | Works for Streamlit UI, AIS validation, preprocessing, CSV logging, Apps Script webhooks, and `pytest` unit tests. |

Always invoke pip as `python -m pip` instead of standalone `pip` so packages install into the exact interpreter you intend to use.

---

## 2. WSL2 Ubuntu Setup Guide (Recommended Local TensorFlow Runtime)

> **Important**: Never disable Windows 11 Smart App Control, Windows Defender, or Code Integrity policies. Running Linux TensorFlow inside WSL2 Ubuntu is the Microsoft-supported solution.

### Step 1: Install WSL2 + Ubuntu (Windows PowerShell as Administrator)

```powershell
wsl --install -d Ubuntu
```

Restart Windows if prompted, then complete your Ubuntu username/password setup.

### Step 2: Set up Python, TensorFlow, and Jupyter Kernel inside Ubuntu

```bash
cd /mnt/c/Users/VENKATESH/OneDrive/Project/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main
bash scripts/setup_wsl.sh
```

### Step 3: Verify TensorFlow Runtime Independently

```bash
source .venv_wsl/bin/activate
python -c "import tensorflow as tf; print('TF:', tf.__version__, 'Keras:', tf.keras.__version__)"
```

---

## 3. Windows Native Python Setup (Anaconda)

Use this for running the local Streamlit dashboard, preprocessing, alert response tests, and non-TF utilities when Smart App Control blocks TensorFlow DLLs.

```powershell
cd "C:\Users\VENKATESH\OneDrive\Project\AI-Detection-Response-for-GPS-Spoofing-on-MASS-main"
powershell -ExecutionPolicy Bypass -File scripts\setup_windows_env.ps1
```

Manual equivalent:

```powershell
C:\Users\VENKATESH\anaconda3\python.exe -m pip install --upgrade pip
C:\Users\VENKATESH\anaconda3\python.exe -m pip install python-dotenv joblib pytest streamlit requests pandas numpy scikit-learn h5py
C:\Users\VENKATESH\anaconda3\python.exe -m ipykernel install --user --name gps-spoofing-win --display-name "Python (GPS Spoofing Anaconda)"
```

---

## 4. Google Colab Setup Guide

1. Upload the project folder (or clone your repository) to Google Drive, e.g. `/content/drive/MyDrive/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main`.
2. Open a Colab notebook and mount Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main
   ```
3. Install dependencies without upgrading Colab's preinstalled TensorFlow unnecessarily:
   ```python
   !python -m pip install -q python-dotenv joblib imbalanced-learn
   ```
4. Train/export `gru_spoofing_detector.h5` and `scaler.joblib` (if not already present):
   ```python
   !python scripts/train_and_export_gru.py
   ```
5. Run `Jyputer notebook/GPS_Response_System_Using_GRU.ipynb` in Colab.

---

## 5. VS Code Setup Guide

1. Open the folder `C:\Users\VENKATESH\OneDrive\Project\AI-Detection-Response-for-GPS-Spoofing-on-MASS-main` in VS Code (`File -> Open Folder...`).
2. Workspace defaults are preconfigured in `.vscode/settings.json` and `.vscode/launch.json`.
3. Select Python interpreter:
   - Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `C:\Users\VENKATESH\anaconda3\python.exe` (or open the folder in VS Code Remote-WSL and select `.venv_wsl/bin/python`).
4. Select Jupyter kernel:
   - Open `Jyputer notebook/GPS_Response_System_Using_GRU.ipynb` -> click **Select Kernel** (top right) -> choose **Python (GPS Spoofing WSL2)** (in WSL) or **Python (GPS Spoofing Anaconda)**.

---

## 6. Model Installation Instructions

The GRU detector searches for `gru_spoofing_detector.h5` in this order:
1. `MODEL_PATH` in `.env`
2. `models/gru_spoofing_detector.h5`
3. `gru_spoofing_detector.h5` (project root)
4. `Jyputer notebook/gru_spoofing_detector.h5`

Copy your original `gru_spoofing_detector.h5` into `models/gru_spoofing_detector.h5`.
If you also saved the fitted `StandardScaler`, place it at `models/scaler.joblib`.

---

## 7. Application Execution & Testing Commands

### Launch Local Web Dashboard

**Windows PowerShell:**
```powershell
cd "C:\Users\VENKATESH\OneDrive\Project\AI-Detection-Response-for-GPS-Spoofing-on-MASS-main"
C:\Users\VENKATESH\anaconda3\python.exe -m streamlit run app.py --server.port 8501
```

**WSL2 Ubuntu:**
```bash
cd /mnt/c/Users/VENKATESH/OneDrive/Project/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main
source .venv_wsl/bin/activate
python -m streamlit run app.py --server.port 8501
```

### Run Automated Tests

```powershell
C:\Users\VENKATESH\anaconda3\python.exe -m pytest -v tests
```

---

## 8. Troubleshooting Guide

### Error A: `'pip' is not recognized`
- **Cause**: Anaconda Scripts folder is not on Windows `PATH`, or Windows Store alias takes precedence.
- **Fix**: Always run `C:\Users\VENKATESH\anaconda3\python.exe -m pip ...` (or activate your venv in WSL2 and run `python -m pip ...`).

### Error B: `conda : The term 'conda' is not recognized`
- **Cause**: Conda shell hook is not initialized in PowerShell.
- **Fix**: Either call `C:\Users\VENKATESH\anaconda3\condabin\conda.bat` directly, or initialize once in Anaconda Prompt with `conda init powershell`.

### Error C: `Program 'python.exe' failed to run: The system cannot find the path specified`
- **Cause**: `C:\Users\VENKATESH\AppData\Local\Microsoft\WindowsApps\python.exe` is a Windows Store App Execution Alias stub.
- **Fix**: Use the full interpreter path `C:\Users\VENKATESH\anaconda3\python.exe` or configure `.vscode/settings.json` (already included).

### Error D & E: `WinError 4551` / `DLL load failed while importing _pywrap_tensorflow_internal` (`_pywrap_tensorflow_common.dll`)
- **Cause**: Windows 11 Smart App Control (Event ID `3077` in `Microsoft-Windows-CodeIntegrity/Operational`) blocks unsigned native TensorFlow DLLs. Reinstalling TensorFlow on Windows will **not** resolve a Code Integrity policy block.
- **Fix**: Keep Windows security protections enabled and run TensorFlow inside **WSL2 Ubuntu** (`scripts/setup_wsl.sh`) or **Google Colab**.

### Google Apps Script Email Notification Failures
- Verify `APPS_SCRIPT_WEBHOOK_URL` is set in `.env` and deployed with *"Execute as: Me"* and *"Who has access: Anyone"*.
- If you previously committed your Apps Script URL in a notebook, redeploy/create a new Web App deployment in Google Apps Script to rotate the URL.
