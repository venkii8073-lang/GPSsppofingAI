# 🛰️ GPS Spoofing Detection & Response Platform (MASS)

A modular AI-powered **GPS/AIS Spoofing Detection, Global Ship Mapping, and Alert Response Platform** for **Maritime Autonomous Surface Ships (MASS)** using a **Gated Recurrent Unit (GRU)** neural network.

> Inspired by: Ines Agrebi, Navneet Popli, and Mohammad Mamun; *GASP-MASS: GPS Attack Simulation, Detection, and Spoofing Protection for Maritime Autonomous Surface Ships*; *IEEE Access, 2025*.

---

## Key Features

- **AIS Data Validation & Provenance**: Validates CSV schemas (`MMSI`, `BaseDateTime`, `LAT`, `LON`, `SOG`, `COG`, `Heading`), coordinate/speed bounds, missing values, and duplicate timestamps, while strictly separating real AIS data from clearly labeled `synthetic_demo` tracks.
- **21-Feature Kinematic & Temporal Preprocessing**: Extracts per-vessel speed, acceleration, wrapped heading delta, rolling moving averages, dead-reckoning prediction error, and 7 temporal features (`year`, `month`, `day`, `hour`, `minute`, `second`, `weekday`), scaled via `StandardScaler` into `(N, 10, 21)` vessel sequences.
- **GRU Spoofing Detection Engine**: Discovers and validates `.h5` Keras/TensorFlow GRU models (`(None, 10, 21)` → `(None, 1)`), checks input tensor shapes, and validates `[0, 1]` probability outputs. Includes a clearly badged non-ML **Simulated Heuristic Scorer** for UI/response testing when TensorFlow or `.h5` weights are unavailable.
- **Stateful Confirmation & Alert Logging**: Per-vessel consecutive detection counter (default threshold `0.5`, confirmation count `2`), reset on normal observations, cooldown deduplication (`CONFIRMED_DEDUPLICATED`), timezone-aware UTC timestamps, and validated CSV persistence (`outputs/spoofing_alerts.csv`).
- **Global Ship Map & Google Maps Integration**: Interactive global Folium map with **Google Maps (Roadmap)**, **Google Satellite (Hybrid)**, and **OpenStreetMap** layers, color-coded vessel status markers, ship trajectories, DMS coordinates, and one-click **Open in Google Maps** links (`https://www.google.com/maps?q=LAT,LON`).
- **Two-Recipient Gmail Notifications (Writing Enabled)**: Send fleet alerts covering all flagged/unconditional ships to **two `@gmail.com` recipients** with an editable Subject and Message body via either:
  1. **One-Click Open & Send in Gmail (Browser)** (pre-filled Gmail Web compose window — no password required), or
  2. **Direct Gmail SMTP** (`smtp.gmail.com:465` SSL with automatic `587` STARTTLS fallback using a 16-character Google App Password).

---

## Repository Structure

```text
AI-Detection-Response-for-GPS-Spoofing-on-MASS-main/
├── app.py                              # Streamlit web dashboard (localhost:8501)
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment configuration template
├── .gitignore                          # Excludes .env, caches, runtime logs/alerts
├── .vscode/                            # VS Code interpreter & launch configs
├── Data/
│   ├── AIS (original dataset).csv      # Real NOAA AIS sample (5,401 rows)
│   ├── cleaned GPS extracted from AIS and dataset.csv
│   └── gps_spoofing data.csv           # Labeled benchmark dataset (6,351 rows)
├── Jyputer notebook/
│   ├── AIS_dataset_(NOAA_AIS_Data_).ipynb
│   ├── Simulator_env.ipynb
│   ├── Dataset_Preprocessing_and_classic_AI_Models_.ipynb
│   ├── Train_Advanced_Models_.ipynb
│   └── GPS_Response_System_Using_GRU.ipynb  # Repaired modular GRU pipeline notebook
├── src/gps_spoofing/
│   ├── __init__.py
│   ├── config.py                       # AppConfig (.env) & rotating file logger
│   ├── data_input.py                   # CSV loader & synthetic demo generator
│   ├── validation.py                   # Schema, range, and missing-value checks
│   ├── preprocessing.py                # 21-feature engineering & 10-step sequences
│   ├── detector.py                     # GRU .h5 discovery, loading & validation
│   ├── geo.py                          # Global ship map & Google Maps URLs
│   ├── response.py                     # Per-vessel confirmation & CSV logger
│   ├── notifier.py                     # Gmail SMTP, Gmail Web compose, Apps Script
│   └── pipeline.py                     # End-to-end DetectionPipeline
├── scripts/
│   ├── setup_wsl.sh                    # WSL2 Ubuntu + TensorFlow + Jupyter kernel setup
│   ├── setup_windows_env.ps1           # Windows Anaconda + Jupyter kernel helper
│   ├── train_and_export_gru.py         # Reproducible GRU trainer & .h5/scaler exporter
│   └── google_apps_script_template.gs  # Optional Google Apps Script template
├── tests/
│   ├── conftest.py
│   ├── test_detector_and_validation.py
│   ├── test_response_and_notifier.py
│   └── test_pipeline_and_app.py
├── docs/
│   └── SETUP_AND_TROUBLESHOOTING.md    # Windows, WSL2, Colab, VS Code, Error A-E guide
├── images/                             # Architecture, STRIDE & pipeline diagrams
└── Resultats/                          # Historical sample outputs & HTML map
```

---

## How to Run the Application (Step-by-Step)

### Step 1: Clone the Repository

```powershell
git clone https://github.com/venkii8073-lang/GPSsppofingAI.git
cd GPSsppofingAI
```

### Step 2: Configure Environment Variables (Optional)

Copy `.env.example` to `.env` (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Optional values in `.env`:
- `MODEL_PATH=models/gru_spoofing_detector.h5`
- `SCALER_PATH=models/scaler.joblib`
- `HEAD_NOTIFICATION_EMAIL=first.head@gmail.com`
- `SECONDARY_NOTIFICATION_EMAIL=second.head@gmail.com`
- `GMAIL_SENDER_EMAIL=sender@gmail.com`
- `GMAIL_APP_PASSWORD=<16-char-google-app-password>`

### Step 3: Set Up Python Environment

#### Option A: Windows 11 PowerShell (Anaconda / Local Web App)

> Note: On Windows 11 with **Smart App Control** enabled, TensorFlow's unsigned DLL (`_pywrap_tensorflow_common.dll`) may be blocked (`WinError 4551`). Do **not** disable Windows security; use Option A to run the web dashboard/tests, and use **Option B (WSL2 Ubuntu)** or **Google Colab** (`docs/SETUP_AND_TROUBLESHOOTING.md`) for native TensorFlow `.h5` inference.

```powershell
C:\Users\VENKATESH\anaconda3\python.exe -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File scripts\setup_windows_env.ps1
```

#### Option B: WSL2 Ubuntu (Recommended for Native TensorFlow Runtime)

```bash
cd /mnt/c/Users/VENKATESH/OneDrive/Project/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main
bash scripts/setup_wsl.sh
source .venv_wsl/bin/activate
```

### Step 4: Place Model & Scaler Artifacts (For Real GRU Inference)

Place your trained model and scaler under `models/`:

```text
models/gru_spoofing_detector.h5
models/scaler.joblib
```

If you need to train and export them from `Data/gps_spoofing data.csv` inside WSL2 Ubuntu or Google Colab:

```bash
python scripts/train_and_export_gru.py
```

### Step 5: Launch the Local Web Application

**Windows PowerShell:**
```powershell
C:\Users\VENKATESH\anaconda3\python.exe -m streamlit run app.py --server.port 8501
```

**WSL2 Ubuntu:**
```bash
source .venv_wsl/bin/activate
python -m streamlit run app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

---

## Application Workflow & Expected Output

1. **Select AIS Input**:
   - Upload your own AIS CSV (`MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading`),
   - Or choose `Data/gps_spoofing data.csv` (labeled benchmark), `Data/AIS (original dataset).csv` (real NOAA AIS sample), or clearly labeled **Synthetic Demonstration Tracks**.
2. **Configure Thresholds (Sidebar)**:
   - Adjust **Spoofing Probability Threshold** (default `0.50`), **Consecutive Detections to Confirm** (default `2`), and **Alert Cooldown (seconds)** (default `300`).
3. **Click `🚀 Run Detection Pipeline`**:
   - **KPI Summary**: Displays `Valid AIS Rows`, `Unique Vessels`, `Evaluated Sequences`, `Pending Alerts`, and `Confirmed Alerts`.
   - **🗺️ Global Ship Map & Google Location**: Interactive world map with **Google Maps (Roadmap)**, **Google Satellite (Hybrid)**, and **OpenStreetMap** layers, color-coded vessel pins, trajectories, DMS coordinates, and clickable **Open in Google Maps** links.
   - **📊 Vessel Predictions**: Full sequence-level predictions table with Google Maps links and **Export Detection Results (CSV)**.
   - **🚨 Pending & Confirmed Alerts**: Separate views of pending and confirmed alerts.
   - **📧 Gmail Notifications**: Enter two `@gmail.com` addresses, edit the pre-filled Subject and Message body (listing all flagged/unconditional ships + Google Maps links), and send via **Open & Send in Gmail (Browser)** or **Direct Gmail SMTP**.
   - **Alert History Log**: Persists all detection records with timezone-aware UTC timestamps to `outputs/spoofing_alerts.csv` with CSV export.

---

## Automated Testing

Run the full `pytest` suite:

```powershell
C:\Users\VENKATESH\anaconda3\python.exe -m pytest -v tests
```

Latest verified run: **17 passed in 5.70s** (`0 failed`, `0 skipped`), covering model discovery, `.h5` inspection, TensorFlow DLL error handling, tensor/feature/probability validation, AIS missing-value cleaning, confirmation/reset/multi-vessel independence, CSV schema validation, global Google Maps helpers, two-recipient Gmail SMTP/compose notifications, and Streamlit app startup.

---

## Security & Known Limitations

- **No Hardcoded Credentials**: Webhook URLs and Gmail credentials must only be supplied via `.env` or session inputs. If you previously committed an Apps Script URL, rotate/redeploy it in Google Apps Script.
- **Windows Smart App Control (`WinError 4551`)**: Native Windows TensorFlow DLL loading is blocked when Smart App Control is active; use WSL2 Ubuntu or Google Colab for native TensorFlow execution.
- **Missing Pretrained Weights**: `gru_spoofing_detector.h5` and `scaler.joblib` are not bundled in the repository and must be placed under `models/` (or generated via `scripts/train_and_export_gru.py` in WSL2/Colab) before running real GRU inference.

For full environment, VS Code, WSL2, Colab, and error troubleshooting instructions, see [docs/SETUP_AND_TROUBLESHOOTING.md](file:///c:/Users/VENKATESH/OneDrive/Project/AI-Detection-Response-for-GPS-Spoofing-on-MASS-main/docs/SETUP_AND_TROUBLESHOOTING.md).
