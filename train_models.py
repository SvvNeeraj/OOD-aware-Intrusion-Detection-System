import glob
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


BASE_DIR = os.path.dirname(__file__)
ARCHIVE_GLOB = os.path.join(BASE_DIR, "archive", "*.parquet")
MODEL_PATH = os.path.join(BASE_DIR, "savemodel.sav")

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

# Model-side columns align with the original notebook naming.
MODEL_FEATURE_NAMES = [
    "Bwd Pkt Len Std",
    "PSH Flag Cnt",
    "Fwd Seg Size Min",
    "Bwd Pkt Len Min",
    "ACK Flag Cnt",
    "Fwd IAT Std",
    "Init Fwd Win Byts",
    "Flow IAT Max",
    "Bwd Pkts/s",
    "Bwd IAT Tot",
    "URG Flag Cnt",
    "Pkt Len Min",
]

SOURCE_FEATURE_MAP = {
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "PSH Flag Cnt": "PSH Flag Count",
    "Fwd Seg Size Min": "Fwd Seg Size Min",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "ACK Flag Cnt": "ACK Flag Count",
    "Fwd IAT Std": "Fwd IAT Std",
    "Init Fwd Win Byts": "Init Fwd Win Bytes",
    "Flow IAT Max": "Flow IAT Max",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Bwd IAT Tot": "Bwd IAT Total",
    "URG Flag Cnt": "URG Flag Count",
    "Pkt Len Min": "Packet Length Min",
}


def normalize_label(value: str) -> str:
    text = str(value).strip()
    text = text.replace("\ufffd", "-").replace("�", "-")
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("Web Attack-", "Web Attack - ")
    if text.lower() == "benign":
        return "Benign"
    return text


def load_dataset() -> pd.DataFrame:
    files = sorted(glob.glob(ARCHIVE_GLOB))
    if not files:
        raise FileNotFoundError("No parquet files found in archive/")

    required_cols = list(SOURCE_FEATURE_MAP.values()) + ["Label"]
    parts = []
    for path in files:
        df = pd.read_parquet(path, columns=required_cols)
        parts.append(df)
        print(f"loaded {os.path.basename(path)}: {len(df)} rows")

    data = pd.concat(parts, ignore_index=True)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data["Label"] = data["Label"].map(normalize_label)
    return data


def build_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = data[[SOURCE_FEATURE_MAP[name] for name in MODEL_FEATURE_NAMES]].copy()
    X.columns = MODEL_FEATURE_NAMES
    y_label = data["Label"]
    return X, y_label


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t = 0.5
    best_f1 = -1.0

    for t in thresholds:
        pred = (probs >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    print(f"anomaly threshold={best_t:.3f}, best_f1={best_f1:.4f}")
    return best_t


def train_and_save() -> None:
    data = load_dataset()
    X_raw, y_label = build_features(data)
    y_anomaly = (y_label != "Benign").astype(int)

    X_train_raw, X_test_raw, y_train, y_test, y_train_label, y_test_label = train_test_split(
        X_raw,
        y_anomaly,
        y_label,
        test_size=0.25,
        random_state=42,
        stratify=y_anomaly,
    )

    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_raw), columns=MODEL_FEATURE_NAMES, index=X_train_raw.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_raw), columns=MODEL_FEATURE_NAMES, index=X_test_raw.index
    )

    anomaly_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    anomaly_model.fit(X_train_scaled, y_train)
    anomaly_probs_test = anomaly_model.predict_proba(X_test_scaled)[:, 1]
    anomaly_threshold = find_best_threshold(y_test.to_numpy(), anomaly_probs_test)
    anomaly_pred = (anomaly_probs_test >= anomaly_threshold).astype(int)
    anomaly_report = classification_report(y_test, anomaly_pred, digits=4, output_dict=True)
    anomaly_cm = confusion_matrix(y_test, anomaly_pred, labels=[0, 1]).tolist()
    print("anomaly model report:")
    print(classification_report(y_test, anomaly_pred, digits=4))

    benign_train = X_train_scaled[y_train == 0]
    ood_model = IsolationForest(
        n_estimators=300,
        contamination=0.01,
        random_state=42,
        n_jobs=-1,
    )
    ood_model.fit(benign_train)
    benign_scores = ood_model.decision_function(benign_train)
    ood_score_threshold = float(np.quantile(benign_scores, 0.01))
    print(f"ood score threshold={ood_score_threshold:.6f}")

    attack_train_mask = y_train_label != "Benign"
    attack_test_mask = y_test_label != "Benign"
    X_attack_train = X_train_scaled[attack_train_mask]
    y_attack_train = y_train_label[attack_train_mask]
    X_attack_test = X_test_scaled[attack_test_mask]
    y_attack_test = y_test_label[attack_test_mask]

    attack_type_model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    attack_type_model.fit(X_attack_train, y_attack_train)
    attack_test_pred = attack_type_model.predict(X_attack_test)
    attack_test_prob = attack_type_model.predict_proba(X_attack_test)
    max_probs = attack_test_prob.max(axis=1)
    correct = attack_test_pred == y_attack_test.to_numpy()
    threshold_candidates = np.linspace(0.5, 0.99, 50)
    selected = None
    for candidate in threshold_candidates:
        keep = max_probs >= candidate
        if keep.sum() == 0:
            continue
        type_acc = float(correct[keep].mean())
        coverage = float(keep.mean())
        if type_acc >= 0.95:
            if selected is None or coverage > selected[0]:
                selected = (coverage, float(candidate), type_acc)
    if selected is None:
        attack_type_conf_threshold = 0.5
    else:
        attack_type_conf_threshold = selected[1]
    print(f"attack type confidence threshold={attack_type_conf_threshold:.4f}")
    print("attack type report:")
    print(classification_report(y_attack_test, attack_test_pred, digits=4))
    attack_report = classification_report(y_attack_test, attack_test_pred, digits=4, output_dict=True)
    attack_labels = [str(v) for v in attack_type_model.classes_]
    attack_cm = confusion_matrix(y_attack_test, attack_test_pred, labels=attack_labels).tolist()

    metrics = {
        "anomaly": {
            "labels": ["Benign", "Attack"],
            "confusion_matrix": anomaly_cm,
            "report": anomaly_report,
            "threshold": anomaly_threshold,
        },
        "attack_type": {
            "labels": attack_labels,
            "confusion_matrix": attack_cm,
            "report": attack_report,
            "confidence_threshold": attack_type_conf_threshold,
        },
    }

    bundle = {
        "bundle_version": 2,
        "feature_names_form": FORM_FEATURE_NAMES,
        "model_feature_names": MODEL_FEATURE_NAMES,
        "source_feature_map": SOURCE_FEATURE_MAP,
        "scaler": scaler,
        "anomaly_model": anomaly_model,
        "anomaly_threshold": anomaly_threshold,
        "ood_model": ood_model,
        "ood_score_threshold": ood_score_threshold,
        "attack_type_model": attack_type_model,
        "attack_type_conf_threshold": attack_type_conf_threshold,
        "label_values": sorted(y_label.unique().tolist()),
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
