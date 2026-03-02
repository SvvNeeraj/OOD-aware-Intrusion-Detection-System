# Network Intrusion Detection System

This project is a full-stack intrusion/anomaly detection system for network log features.

It includes:
1. User authentication and navigation app (Node.js + Express + MongoDB)
2. ML inference service (Flask)
3. Single-record prediction
4. Batch CSV/LOG upload prediction
5. Unknown/OOD (out-of-distribution) detection
6. Attack-type classification for detected anomalies
7. Evaluation page with confusion matrices and per-class precision/recall

## Project Goal

Manual log analysis is slow and hard to scale.  
This project automates detection of suspicious network behavior using trained ML models and provides clear output for operators.

## Dataset

Training uses CICIDS-style parquet files in:

`archive/*.parquet`

Example classes in the data:
1. Benign
2. Bot
3. DDoS
4. DoS variants
5. FTP-Patator
6. SSH-Patator
7. Web Attack variants
8. PortScan
9. Infiltration
10. Heartbleed

## Current Model Pipeline

Training script: `train_models.py`

It trains and stores a bundle in `savemodel.sav` with:
1. `anomaly_model` (binary benign vs attack)
2. `ood_model` (Isolation Forest for unknown/out-of-distribution input)
3. `attack_type_model` (multi-class attack classifier)
4. `scaler` (MinMaxScaler)
5. thresholds and evaluation metrics

## Inference Logic

Flask app: `deploy.py`

Single prediction route: `/`
1. Accepts 12 features
2. Supports `input_mode`: `auto`, `raw`, `normalized`
3. Validates numeric/finite input
4. Applies scaling when needed
5. Predicts anomaly score
6. Runs OOD check
7. Returns:
   - `NO ANOMALY DETECTED!!!` (Type: Benign), or
   - `ANOMALY DETECTED!!!` (Type: specific attack), or
   - `ANOMALY DETECTED!!!` (Type: `Unknown/OOD`)

## New Features Added

### 1) Automatic CSV/LOG to Feature Extraction

Batch route: `/batch`

Supports:
1. `.csv`
2. `.log`
3. `.txt`

Accepted formats:
1. CSV columns (CICIDS-style names or model feature names)
2. Log lines in `key=value` or `key:value` format
3. JSON lines (one JSON object per line)

Batch output includes:
1. Detection label
2. Attack type
3. Anomaly score
4. OOD score
5. Mode used
6. Summary counts (benign/anomaly/OOD)

### 2) Model Evaluation Page

Evaluation route: `/evaluation`

Shows:
1. Anomaly detection confusion matrix
2. Anomaly per-class precision/recall/F1/support
3. Attack-type confusion matrix
4. Attack-type per-class precision/recall/F1/support

## Application Architecture

### Node app (port 5001)

Main file: `src/index.js`

Responsibilities:
1. Signup/login with MongoDB
2. Render UI pages
3. Redirect to Flask pages for:
   - `/input`
   - `/batch`
   - `/evaluation`

### Flask app (port 5000)

Main file: `deploy.py`

Responsibilities:
1. ML inference for single input
2. Batch file prediction
3. Evaluation page rendering

## Quick Start

Run from project root: `LOG-ANALYSIS`

### 1) Install Node dependencies

```powershell
npm install
```

### 2) Install Python dependencies

```powershell
pip install flask pandas numpy scikit-learn joblib pyarrow
```

### 3) Train/retrain models

```powershell
python train_models.py
```

### 4) Start Flask server

```powershell
python deploy.py
```

### 5) Start Node server

```powershell
node .\src\index.js
```

Open:
1. Node app: `http://localhost:5001`
2. Flask single input: `http://127.0.0.1:5000/`
3. Flask batch: `http://127.0.0.1:5000/batch`
4. Flask evaluation: `http://127.0.0.1:5000/evaluation`

## Core Files

1. `src/index.js` - Node routes and redirects
2. `src/config.js` - MongoDB schema/connection
3. `views/*.ejs` - Node-rendered pages
4. `deploy.py` - Flask inference + batch + evaluation routes
5. `train_models.py` - Model training and bundle creation
6. `templates/index.html` - Single prediction UI
7. `templates/batch.html` - Batch upload UI
8. `templates/evaluation.html` - Evaluation UI
9. `archive/*.parquet` - Training data files
10. `savemodel.sav` - Trained model bundle

## Notes

1. No ML system can guarantee perfect classification for every arbitrary input value.
2. This project handles such cases using OOD logic and marks them as `Unknown/OOD`.
3. Re-run `train_models.py` whenever training data changes.
