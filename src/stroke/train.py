import argparse
import json
import os
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def infer_feature_types(df: pd.DataFrame, target: str) -> Tuple[list[str], list[str]]:
    candidate_cols = [c for c in df.columns if c != target]
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in candidate_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def build_pipeline(numeric_cols: list[str], categorical_cols: list[str], max_iter: int) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    clf = LogisticRegression(
        max_iter=max_iter,
        n_jobs=None,
        class_weight="balanced",
        solver="lbfgs",
    )

    model = Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])
    return model


def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
    }
    metrics["report"] = classification_report(y_true, y_pred, output_dict=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/stroke.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    csv_path = cfg["dataset"]["csv_path"]
    target = cfg["dataset"].get("target", "stroke")
    test_size = float(cfg["dataset"].get("test_size", 0.2))
    val_size = float(cfg["dataset"].get("val_size", 0.1))
    random_state = int(cfg["dataset"].get("random_state", 42))
    output_dir = Path(cfg.get("output_dir", "models/stroke"))
    max_iter = int(cfg.get("training", {}).get("max_iter", 2000))

    df = pd.read_csv(csv_path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in CSV")

    # Drop rows with missing target
    df = df[~df[target].isna()].copy()
    y = df[target].astype(int).values
    X = df.drop(columns=[target])

    # Split into train/val/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # Derive val from train
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, stratify=y_train, random_state=random_state
    )

    numeric_cols, categorical_cols = infer_feature_types(pd.concat([X_train, X_val]), target="__unused__")
    model = build_pipeline(numeric_cols, categorical_cols, max_iter=max_iter)

    model.fit(X_train, y_train)

    y_val_prob = model.predict_proba(X_val)[:, 1]
    y_test_prob = model.predict_proba(X_test)[:, 1]

    val_metrics = evaluate(y_val, y_val_prob)
    test_metrics = evaluate(y_test, y_test_prob)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    with open(output_dir / "metrics_val.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)
    with open(output_dir / "metrics_test.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    print("Saved model to", output_dir / "model.joblib")
    print("Validation ROC-AUC:", val_metrics["roc_auc"])
    print("Test ROC-AUC:", test_metrics["roc_auc"])


if __name__ == "__main__":
    main()


