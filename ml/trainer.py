import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, r2_score, mean_squared_error
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier, XGBRegressor
from config import ARTIFACTS_DIR, CV_FOLDS, MIN_ROWS_FOR_HOLDOUT
from ml.model import EncodedClassifier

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
    """Raw features and labels. Encoding and imputing live inside the saved Pipeline."""
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=[target_column])
    return df.drop(columns=[target_column]), df[target_column]


def split_holdout(X, y, task_type: str):
    """Set aside 20% the agent never sees. Returns (X_train, X_test, y_train, y_test)."""
    if len(X) < MIN_ROWS_FOR_HOLDOUT:
        return X, None, y, None
    stratify = None
    if task_type == "classification" and y.value_counts().min() >= 2 and y.nunique() <= len(y) // 5:
        stratify = y
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)


def build_pipeline(X, model):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    text = [c for c in X.columns if c not in numeric]
    steps = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", StandardScaler())]), numeric),
        ("text", Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                           ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                    max_categories=30, sparse_output=False))]), text),
    ])
    return Pipeline([("prepare", steps), ("model", model)])


def train_model(run_id: str, model_name: str, model_params: dict, X, y, task_type: str):
    catalog = CLASSIFIERS if task_type == "classification" else REGRESSORS
    ModelClass = catalog.get(model_name)
    if ModelClass is None:
        return None, {}

    safe_params = {k: v for k, v in model_params.items() if k in ModelClass().get_params()}
    estimator = ModelClass(**safe_params)
    if ModelClass is XGBClassifier:
        estimator = EncodedClassifier(estimator)
    model = build_pipeline(X, estimator)

    scoring = "f1_weighted" if task_type == "classification" else "r2"
    try:
        scores = cross_val_score(model, X, y, cv=CV_FOLDS, scoring=scoring, error_score="raise")
        model.fit(X, y)
    except ValueError as e:
        return None, {"error": str(e)[:500]}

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


def finalize_model(artifact_path: str, dataset_path: str, target_column: str, task_type: str):
    """Score the winner once on the holdout rows, then refit it on all rows and save it."""
    X, y = load_and_preprocess(dataset_path, target_column)
    X_train, X_test, y_train, y_test = split_holdout(X, y, task_type)
    model = joblib.load(artifact_path)
    score = None
    if X_test is not None:
        predicted = model.predict(X_test)
        if task_type == "classification":
            score = float(f1_score(y_test, predicted, average="weighted"))
        else:
            score = float(r2_score(y_test, predicted))
        model.fit(X, y)
        joblib.dump(model, artifact_path)
    return score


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
