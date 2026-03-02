# Network Intrusion Detection System

An OOD-aware, machine learning based network intrusion detection system with:
1. Login-enabled web UI
2. Single prediction
3. Batch CSV/LOG analysis
4. Unknown/OOD detection
5. Attack-type classification
6. Model evaluation dashboard (confusion matrix + per-class metrics)

## Problem This Project Solves

Manual log analysis is slow and error-prone.  
This project automates detection of suspicious network traffic patterns and provides clear outputs for security triage.

## High-Level Architecture

```mermaid
flowchart LR
    U[User] --> N[Node.js App :5001<br/>Auth + Navigation]
    N -->|/input /batch /evaluation| F[Flask ML Service :5000]

    F --> S[Single Inference]
    F --> B[Batch CSV/LOG Inference]
    F --> E[Evaluation Page]

    A[archive/*.parquet<br/>CICIDS-style data] --> T[train_models.py]
    T --> M[savemodel.sav<br/>Model Bundle]
    M --> F

    S --> O1[Detection + Type + Scores]
    B --> O2[Row-wise Results + Summary]
    E --> O3[Confusion Matrix + Precision/Recall]
```

## Core Features

1. Binary anomaly detection (`Benign` vs `Attack`)
2. Unknown/OOD handling for out-of-distribution inputs
3. Multi-class attack type prediction for detected attacks
4. Automatic CSV/LOG feature extraction (no manual typing required for batch)
5. Evaluation page with retrain metrics

## Model Pipeline

Training script: `train_models.py`

Model bundle (`savemodel.sav`) contains:
1. `anomaly_model` (Random Forest)
2. `ood_model` (Isolation Forest)
3. `attack_type_model` (Random Forest)
4. `scaler` (MinMaxScaler)
5. Thresholds and metrics

Latest retrain snapshot:
1. Anomaly accuracy: `0.9987`
2. Attack-type accuracy: `0.9965`

## End-to-End Workflow

### Training Workflow

1. Read CICIDS-style parquet files from `archive/`
2. Select required 12 features
3. Clean NaN/inf values
4. Train anomaly + OOD + attack-type models
5. Save `savemodel.sav` with metrics

### Inference Workflow

1. User submits input from UI or uploads file
2. Flask validates and maps feature columns
3. Input mode processing:
   - `raw`: scale using trained scaler
   - `normalized`: values must be `0..1`
   - `auto`: choose based on value range
4. Predict anomaly score + OOD score
5. Produce final output:
   - `NO ANOMALY DETECTED!!!` (Type: Benign)
   - `ANOMALY DETECTED!!!` (Type: specific attack)
   - `ANOMALY DETECTED!!!` (Type: Unknown/OOD)

## Routes

### Node App (`src/index.js`, port `5001`)

1. `/` login page
2. `/signup` signup page
3. `/input` redirect/render single prediction flow
4. `/batch` redirect to Flask batch page
5. `/evaluation` redirect to Flask evaluation page

### Flask App (`deploy.py`, port `5000`)

1. `/` single prediction page
2. `/batch` batch CSV/LOG upload page
3. `/evaluation` model evaluation page

## Batch Input Formats

Supported files:
1. `.csv`
2. `.log`
3. `.txt`

Supported content:
1. CICIDS-style CSV columns
2. Model feature columns
3. `key=value` or `key:value` log lines
4. JSON lines (one JSON object per line)

## Project Structure

1. `src/` Node backend + Mongo config
2. `views/` Node EJS pages
3. `templates/` Flask HTML pages (`index`, `batch`, `evaluation`)
4. `deploy.py` Flask inference service
5. `train_models.py` training pipeline
6. `archive/` training parquet files
7. `savemodel.sav` trained model bundle
8. `static/` and `public/` styling/assets

## Setup and Run

From project root: `Intrusion_Detection_System`

### 1) Install dependencies

```powershell
npm install
pip install flask pandas numpy scikit-learn joblib pyarrow
```

### 2) Retrain models (recommended after dataset changes)

```powershell
python train_models.py
```

### 3) Run Flask service

```powershell
python deploy.py
```

### 4) Run Node service (new terminal)

```powershell
node .\src\index.js
```

### 5) Open in browser

1. Node app: `http://localhost:5001`
2. Single inference: `http://127.0.0.1:5000/`
3. Batch analysis: `http://127.0.0.1:5000/batch`
4. Evaluation: `http://127.0.0.1:5000/evaluation`

## Known Constraints

1. No ML model is perfect for every arbitrary numeric input.
2. This project mitigates risky out-of-range inputs using OOD detection.
3. For best accuracy, use CICIDS-like real flow features rather than random synthetic values.

## Optional Docs/Artifacts

1. `project.pptx`
2. `Report of PS.docx`
