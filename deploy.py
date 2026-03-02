import io
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

FORM_FEATURE_NAMES = [
    "Bwd_Pkt_Len_Std",
    "PSH_Flag_Cnt",
    "Fwd_Seg_Size_Min",
    "Bwd_Pkt_Len_Min",
    "ACK_Flag_Cnt",
    "Fwd_IAT_Std",
    "Init_Fwd_Win_Byts",
    "Flow_IAT_Max",
    "Bwd_Pkts/s",
    "Bwd_IAT_Tot",
    "URG_Flag_Cnt",
    "Pkt_Len_Min",
]

VALID_INPUT_MODES = {"auto", "raw", "normalized"}

MODEL_PATH = os.path.join(os.path.dirname(__file__), "savemodel.sav")
bundle = joblib.load(MODEL_PATH)

if not isinstance(bundle, dict) or "anomaly_model" not in bundle:
    raise RuntimeError(
        "Invalid model bundle. Run train_models.py to create a bundle with anomaly/OOD/attack-type models."
    )

MODEL_FEATURE_NAMES = bundle.get("model_feature_names", FORM_FEATURE_NAMES)
SOURCE_FEATURE_MAP = bundle.get("source_feature_map", {})
SCALER = bundle.get("scaler")
ANOMALY_MODEL = bundle["anomaly_model"]
ANOMALY_THRESHOLD = float(bundle.get("anomaly_threshold", 0.5))
OOD_MODEL = bundle.get("ood_model")
OOD_SCORE_THRESHOLD = float(bundle.get("ood_score_threshold", -0.01))
ATTACK_TYPE_MODEL = bundle.get("attack_type_model")
ATTACK_TYPE_CONF_THRESHOLD = float(bundle.get("attack_type_conf_threshold", 0.5))
MODEL_METRICS = bundle.get("metrics")
TRAIN_MIN = (
    pd.Series(SCALER.data_min_, index=MODEL_FEATURE_NAMES) if SCALER is not None else None
)
TRAIN_MAX = (
    pd.Series(SCALER.data_max_, index=MODEL_FEATURE_NAMES) if SCALER is not None else None
)


def normalize_col_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def build_column_aliases() -> dict:
    aliases = {}
    for form_name, model_name in zip(FORM_FEATURE_NAMES, MODEL_FEATURE_NAMES):
        aliases[normalize_col_name(form_name)] = model_name
        aliases[normalize_col_name(model_name)] = model_name
        source_name = SOURCE_FEATURE_MAP.get(model_name)
        if source_name:
            aliases[normalize_col_name(source_name)] = model_name
    return aliases


COLUMN_ALIASES = build_column_aliases()


def make_empty_context():
    return {
        "prediction": None,
        "attack_type": None,
        "anomaly_score": None,
        "ood_score": None,
        "mode_used": None,
        "input_error": None,
        "input_mode": "auto",
    }


def read_uploaded_dataframe(file_storage):
    filename = (file_storage.filename or "").lower()
    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    if filename.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw_bytes))
    if filename.endswith(".txt") or filename.endswith(".log"):
        return parse_log_text(raw_bytes.decode("utf-8", errors="ignore"))

    # Try CSV parse as fallback when extension is unknown.
    try:
        return pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError("Unsupported file format. Use .csv, .log, or .txt") from exc


def parse_log_text(text: str) -> pd.DataFrame:
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # JSON line support.
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
                continue
        except json.JSONDecodeError:
            pass

        # key=value or key:value pairs separated by comma/space/semicolon.
        pairs = re.findall(r"([^=,:;]+?)\s*[:=]\s*([^,;]+)", line)
        if pairs:
            parsed = {}
            for key, value in pairs:
                parsed[key.strip()] = value.strip()
            rows.append(parsed)

    if not rows:
        raise ValueError(
            "Could not parse log file. Use CSV or key=value / key:value format lines."
        )
    return pd.DataFrame(rows)


def extract_model_features(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        target = COLUMN_ALIASES.get(normalize_col_name(col))
        if target and target not in rename_map.values():
            rename_map[col] = target

    mapped = df.rename(columns=rename_map)
    missing = [c for c in MODEL_FEATURE_NAMES if c not in mapped.columns]
    if missing:
        raise ValueError(
            "Missing required feature columns: "
            + ", ".join(missing)
            + ". Provide CICIDS-style columns or the 12 model feature names."
        )

    features = mapped[MODEL_FEATURE_NAMES].copy()
    for col in MODEL_FEATURE_NAMES:
        features[col] = pd.to_numeric(features[col], errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan).dropna()

    if features.empty:
        raise ValueError("No valid numeric rows after parsing and cleaning.")
    return features


def run_predictions(feature_df: pd.DataFrame, input_mode: str):
    if input_mode not in VALID_INPUT_MODES:
        input_mode = "auto"

    raw_out_of_range = np.array([False] * len(feature_df))

    if SCALER is None:
        model_df = feature_df.copy()
        mode_used = pd.Series(["unscaled-model"] * len(feature_df), index=feature_df.index)
    else:
        if input_mode == "normalized":
            bad_mask = ((feature_df < 0) | (feature_df > 1)).any(axis=1)
            if bool(bad_mask.any()):
                raise ValueError("Normalized mode requires values in [0, 1].")
            model_df = feature_df.copy()
            mode_used = pd.Series(["normalized"] * len(feature_df), index=feature_df.index)
        elif input_mode == "raw":
            raw_out_of_range = ((feature_df < TRAIN_MIN) | (feature_df > TRAIN_MAX)).any(axis=1).to_numpy()
            scaled = SCALER.transform(feature_df)
            model_df = pd.DataFrame(scaled, columns=MODEL_FEATURE_NAMES, index=feature_df.index)
            mode_used = pd.Series(["raw-scaled"] * len(feature_df), index=feature_df.index)
        else:
            raw_mask = ((feature_df < 0) | (feature_df > 1)).any(axis=1)
            range_mask = ((feature_df < TRAIN_MIN) | (feature_df > TRAIN_MAX)).any(axis=1)
            raw_out_of_range = (raw_mask & range_mask).to_numpy()
            scaled = pd.DataFrame(
                SCALER.transform(feature_df), columns=MODEL_FEATURE_NAMES, index=feature_df.index
            )
            model_df = feature_df.copy()
            model_df.loc[raw_mask] = scaled.loc[raw_mask]
            mode_used = pd.Series("normalized(auto)", index=feature_df.index)
            mode_used.loc[raw_mask] = "raw-scaled(auto)"

    anomaly_scores = ANOMALY_MODEL.predict_proba(model_df)[:, 1]
    anomaly_pred = anomaly_scores >= ANOMALY_THRESHOLD

    if OOD_MODEL is not None:
        ood_scores = OOD_MODEL.decision_function(model_df)
        ood_pred = (ood_scores < OOD_SCORE_THRESHOLD) | raw_out_of_range
    else:
        ood_scores = np.array([np.nan] * len(model_df))
        ood_pred = np.array([False] * len(model_df))

    detection = np.where(anomaly_pred | ood_pred, "ANOMALY DETECTED!!!", "NO ANOMALY DETECTED!!!")

    attack_type = np.array(["Benign"] * len(model_df), dtype=object)
    attack_type[ood_pred] = "Unknown/OOD"

    if ATTACK_TYPE_MODEL is not None:
        attack_idx = np.where((~ood_pred) & anomaly_pred)[0]
        if len(attack_idx) > 0:
            type_probs = ATTACK_TYPE_MODEL.predict_proba(model_df.iloc[attack_idx])
            best_idx = np.argmax(type_probs, axis=1)
            best_conf = np.max(type_probs, axis=1)
            best_labels = ATTACK_TYPE_MODEL.classes_[best_idx]
            for pos, label, conf in zip(attack_idx, best_labels, best_conf):
                if conf >= ATTACK_TYPE_CONF_THRESHOLD:
                    attack_type[pos] = f"{label} ({conf:.3f})"
                else:
                    attack_type[pos] = f"Unknown Attack Type ({conf:.3f})"
    else:
        attack_type[(~ood_pred) & anomaly_pred] = "Attack"

    result_df = feature_df.copy()
    result_df["Detection"] = detection
    result_df["Attack_Type"] = attack_type
    result_df["Anomaly_Score"] = np.round(anomaly_scores, 6)
    result_df["OOD_Score"] = np.round(ood_scores, 6)
    result_df["OOD_Flag"] = ood_pred
    result_df["Mode_Used"] = mode_used.values

    summary = {
        "total_rows": int(len(result_df)),
        "anomaly_count": int((result_df["Detection"] == "ANOMALY DETECTED!!!").sum()),
        "ood_count": int(result_df["OOD_Flag"].sum()),
        "benign_count": int((result_df["Detection"] == "NO ANOMALY DETECTED!!!").sum()),
    }
    return result_df, summary


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = make_empty_context()

    if request.method == "POST":
        input_mode = request.form.get("input_mode", "auto").strip().lower()
        if input_mode not in VALID_INPUT_MODES:
            input_mode = "auto"
        ctx["input_mode"] = input_mode

        try:
            values = [float(request.form[name]) for name in FORM_FEATURE_NAMES]
        except (ValueError, KeyError):
            ctx["input_error"] = "Invalid input. Enter numeric values for all 12 features."
            return render_template("index.html", **ctx)

        if not np.isfinite(values).all():
            ctx["input_error"] = "Invalid input. Use finite numeric values only."
            return render_template("index.html", **ctx)

        single_df = pd.DataFrame([values], columns=MODEL_FEATURE_NAMES)
        try:
            result_df, _ = run_predictions(single_df, input_mode)
        except ValueError as exc:
            ctx["input_error"] = str(exc)
            return render_template("index.html", **ctx)

        row = result_df.iloc[0]
        ctx["prediction"] = row["Detection"]
        ctx["attack_type"] = row["Attack_Type"]
        ctx["anomaly_score"] = float(row["Anomaly_Score"])
        ood = row["OOD_Score"]
        ctx["ood_score"] = None if pd.isna(ood) else float(ood)
        ctx["mode_used"] = row["Mode_Used"]

    return render_template("index.html", **ctx)


@app.route("/batch", methods=["GET", "POST"])
def batch_predict():
    ctx = {
        "input_error": None,
        "summary": None,
        "columns": None,
        "rows": None,
        "input_mode": "auto",
    }

    if request.method == "POST":
        input_mode = request.form.get("input_mode", "auto").strip().lower()
        if input_mode not in VALID_INPUT_MODES:
            input_mode = "auto"
        ctx["input_mode"] = input_mode

        file_storage = request.files.get("data_file")
        if file_storage is None or not file_storage.filename:
            ctx["input_error"] = "Please upload a CSV/LOG file."
            return render_template("batch.html", **ctx)

        try:
            raw_df = read_uploaded_dataframe(file_storage)
            feature_df = extract_model_features(raw_df)
            result_df, summary = run_predictions(feature_df, input_mode)
        except ValueError as exc:
            ctx["input_error"] = str(exc)
            return render_template("batch.html", **ctx)
        except Exception:
            ctx["input_error"] = "Unable to process the uploaded file."
            return render_template("batch.html", **ctx)

        ctx["summary"] = summary
        display_df = result_df.reset_index(drop=True).head(200)
        ctx["columns"] = display_df.columns.tolist()
        ctx["rows"] = display_df.to_dict(orient="records")

    return render_template("batch.html", **ctx)


@app.route("/evaluation", methods=["GET"])
def evaluation():
    if not MODEL_METRICS:
        return render_template(
            "evaluation.html",
            metrics_available=False,
            message="Metrics not found in model bundle. Run train_models.py to generate evaluation artifacts.",
        )

    anomaly = MODEL_METRICS.get("anomaly", {})
    attack = MODEL_METRICS.get("attack_type", {})

    def report_rows(report_dict):
        rows = []
        for label, values in report_dict.items():
            if isinstance(values, dict) and "precision" in values:
                rows.append(
                    {
                        "label": label,
                        "precision": round(float(values.get("precision", 0.0)), 4),
                        "recall": round(float(values.get("recall", 0.0)), 4),
                        "f1": round(float(values.get("f1-score", 0.0)), 4),
                        "support": int(values.get("support", 0)),
                    }
                )
        return rows

    return render_template(
        "evaluation.html",
        metrics_available=True,
        anomaly_labels=anomaly.get("labels", []),
        anomaly_cm=anomaly.get("confusion_matrix", []),
        anomaly_rows=report_rows(anomaly.get("report", {})),
        anomaly_threshold=anomaly.get("threshold", ANOMALY_THRESHOLD),
        attack_labels=attack.get("labels", []),
        attack_cm=attack.get("confusion_matrix", []),
        attack_rows=report_rows(attack.get("report", {})),
        attack_conf_threshold=attack.get(
            "confidence_threshold", ATTACK_TYPE_CONF_THRESHOLD
        ),
    )


if __name__ == "__main__":
    app.run(debug=True)
