import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, r2_score, mean_squared_error
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier, XGBRegressor
from config import ARTIFACTS_DIR, CV_FOLDS

CLASSIFIERS = {
    "LogisticRegression": LogisticRegression,
    "RandomForest": RandomForestClassifier,
    "GradientBoosting": GradientBoostingClassifier,
    "XGBoost": XGBClassifier,
    "KNN": KNeighborsClassifier,
    "SVM": SVC,
}

REGRESSORS = {
    "Ridge": Ridge,
    "RandomForest": RandomForestRegressor,
    "GradientBoosting": GradientBoostingRegressor,
    "XGBoost": XGBRegressor,
    "SVM": SVR,
}


def load_and_preprocess(dataset_path: str, target_column: str):
    df = pd.read_csv(dataset_path)
    df = df.dropna()

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Encode categoricals — explicit dtypes avoid relying on pandas'
    # deprecated behavior of folding "string" into "object" selection
    for col in X.select_dtypes(include=["object", "string"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == object:
        y = LabelEncoder().fit_transform(y)

    return X, y


def train_model(run_id: str, model_name: str, model_params: dict, X, y, task_type: str):
    catalog = CLASSIFIERS if task_type == "classification" else REGRESSORS
    ModelClass = catalog.get(model_name)
    if ModelClass is None:
        return None, {}

    safe_params = {k: v for k, v in model_params.items() if k in ModelClass().get_params()}
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", ModelClass(**safe_params))
    ])

    scoring = "f1_weighted" if task_type == "classification" else "r2"
    scores = cross_val_score(model, X, y, cv=CV_FOLDS, scoring=scoring)

    model.fit(X, y)

    metrics = {
        "cv_mean": float(np.mean(scores)),
        "cv_std": float(np.std(scores)),
        "scoring": scoring
    }

    # Save artifact
    artifact_path = ARTIFACTS_DIR / f"{run_id}_{model_name}.pkl"
    joblib.dump(model, artifact_path)

    # Save training plot
    plot_path = ARTIFACTS_DIR / f"{run_id}_{model_name}_cv.png"
    fig, ax = plt.subplots()
    ax.bar(range(CV_FOLDS), scores, color="steelblue")
    ax.axhline(np.mean(scores), color="red", linestyle="--", label=f"Mean: {np.mean(scores):.3f}")
    ax.set_title(f"{model_name} — CV Scores")
    ax.set_xlabel("Fold")
    ax.set_ylabel(scoring)
    ax.legend()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    return str(artifact_path), metrics


def get_dataset_summary(dataset_path: str, target_column: str) -> dict:
    df = pd.read_csv(dataset_path)
    n_classes = df[target_column].nunique()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "features": [c for c in df.columns if c != target_column],
        "target": target_column,
        "n_unique_targets": n_classes,
        "missing_values": int(df.isnull().sum().sum()),
        "dtypes": df.dtypes.astype(str).to_dict()
    }
