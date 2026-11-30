"""Scikit-learn asosida tez va toza Machine Learning pipeline yordamchilari."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Sonli va kategoriyali ustunlarni avtomatik ajratib, toza preprocessing pipeline quradi."""
    num_cols = list(X.select_dtypes(include="number").columns)
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("X jadvalida kamida bitta ustun bo'lishi kerak")
    return ColumnTransformer(transformers)


def evaluate_regression_baselines(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Regressiya masalasi uchun tayanch (baseline) modellarni o'qitadi va MAE, RMSE, R2 bo'yicha solishtiradi."""
    if target_col not in df.columns:
        raise KeyError(f"Target ustun topilmadi: {target_col}")

    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models: dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=random_state),
    }

    rows = []
    fitted: dict[str, Pipeline] = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
                "RMSE": round(float(root_mean_squared_error(y_test, preds)), 4),
                "R2": round(float(r2_score(y_test, preds)), 4),
            }
        )
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    return results, fitted


def evaluate_classification_baselines(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Klassifikatsiya masalasi uchun tayanch modellarni o'qitadi va Accuracy/Precision/Recall/F1 hisoblaydi."""
    if target_col not in df.columns:
        raise KeyError(f"Target ustun topilmadi: {target_col}")

    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    average = "binary" if y.nunique() == 2 else "weighted"
    pos_label = y.unique()[0] if average == "binary" and not pd.api.types.is_numeric_dtype(y) else 1

    models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=random_state),
    }

    rows = []
    fitted: dict[str, Pipeline] = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        kwargs = {"average": average, "zero_division": 0}
        if average == "binary":
            kwargs["pos_label"] = pos_label
        rows.append(
            {
                "model": name,
                "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "Precision": round(float(precision_score(y_test, preds, **kwargs)), 4),
                "Recall": round(float(recall_score(y_test, preds, **kwargs)), 4),
                "F1": round(float(f1_score(y_test, preds, **kwargs)), 4),
            }
        )
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    return results, fitted
