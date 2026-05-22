import json
import os
import re
import unicodedata
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import LinearSVC


RANDOM_STATE = 42
DATA_PATH = "dataset/comment_data.csv"
OUTPUT_DIR = "outputs/deploy_svm_level3"
MODEL_FILENAME = "svm_level3.joblib"

TIER3 = {"vv": "w", "|3": "b", "ph": "f", "ck": "k"}
TIER1 = {
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "0": "o",
    "7": "t",
    "6": "b",
    "9": "g",
}
TIER2 = {"@": "a", "|": "l", "!": "i", "$": "s", "+": "t"}


def apply_leet_normalization(text: str) -> str:
    for _ in range(3):
        for old, new in TIER3.items():
            text = text.replace(old, new)
        for old, new in TIER1.items():
            text = text.replace(old, new)
        for old, new in TIER2.items():
            text = text.replace(old, new)
    return text


def preprocess_level1(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"&\w+;", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_level2(text: str) -> str:
    text = preprocess_level1(text)
    text = apply_leet_normalization(text)
    return text


def preprocess_level3(text: str) -> str:
    text = preprocess_level2(text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\b(\w\.){2,}\w\b", lambda m: m.group().replace(".", ""), text)
    text = re.sub(r"\b(\w-){2,}\w\b", lambda m: m.group().replace("-", ""), text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    texts = df["komentar"].fillna("").astype(str)
    labels = pd.to_numeric(df["label"], errors="coerce")
    mask = labels.isin([0, 1]) & (texts.str.strip() != "")
    texts = texts[mask].tolist()
    labels = labels[mask].astype(int).to_numpy()

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print(f"Dataset: {len(texts)} samples")
    print(f"Train: {len(x_train_raw)} | Test: {len(x_test_raw)}")

    x_train = [preprocess_level3(t) for t in x_train_raw]
    x_test = [preprocess_level3(t) for t in x_test_raw]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True,
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    ros = RandomOverSampler(random_state=RANDOM_STATE)
    x_train_res, y_train_res = ros.fit_resample(x_train_vec, y_train)
    print(f"Vocabulary: {len(vectorizer.vocabulary_)}")
    print(f"Oversampled train rows: {x_train_vec.shape[0]} -> {x_train_res.shape[0]}")

    grid = GridSearchCV(
        LinearSVC(random_state=RANDOM_STATE),
        param_grid={"C": [0.1, 1, 10]},
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(x_train_res, y_train_res)
    best_c = float(grid.best_params_["C"])
    print(f"Best LinearSVC C: {best_c} | CV F1: {grid.best_score_:.4f}")

    model = CalibratedClassifierCV(
        estimator=LinearSVC(C=best_c, random_state=RANDOM_STATE),
        method="sigmoid",
        cv=5,
        n_jobs=-1,
    )
    model.fit(x_train_res, y_train_res)

    y_pred = model.predict(x_test_vec)
    y_prob = model.predict_proba(x_test_vec)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_positive": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "mean_p_judol": float(np.mean(y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, target_names=["CLEAN", "JUDOL"], zero_division=0),
    }

    metadata = {
        "model_type": "Calibrated LinearSVC",
        "base_model": "LinearSVC",
        "preprocessing_level": 3,
        "feature_extraction": "TfidfVectorizer word ngrams (1,2), max_features=50000, sublinear_tf=True",
        "dataset": DATA_PATH,
        "random_state": RANDOM_STATE,
        "best_c": best_c,
        "cv_f1": float(grid.best_score_),
        "labels": {"0": "CLEAN", "1": "JUDOL"},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }

    bundle = {
        "model": model,
        "vectorizer": vectorizer,
        "metadata": metadata,
    }

    model_path = os.path.join(OUTPUT_DIR, MODEL_FILENAME)
    report_path = os.path.join(OUTPUT_DIR, "svm_level3_report.json")
    joblib.dump(bundle, model_path, compress=3)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model bundle: {model_path}")
    print(f"Saved report: {report_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
