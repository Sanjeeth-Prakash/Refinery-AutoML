import joblib
import pandas as pd
import pytest
from ml.trainer import (load_and_preprocess, train_model, get_dataset_summary,
                        split_holdout, finalize_model)


@pytest.fixture
def classification_csv(tmp_path):
    df = pd.DataFrame({
        "age": [22, 38, 26, 35, 28, 54, 2, 27, 14, 4] * 3,
        "fare": [7.25, 71.28, 7.92, 53.1, 8.05, 51.86, 21.07, 11.13, 30.07, 16.7] * 3,
        "sex": ["male", "female", "female", "female", "male"] * 6,
        "survived": [0, 1, 1, 1, 0, 0, 0, 1, 1, 1] * 3,
    })
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def regression_csv(tmp_path):
    df = pd.DataFrame({
        "x1": list(range(30)),
        "x2": [v * 2.1 for v in range(30)],
        "target": [v * 3 + 1 for v in range(30)],
    })
    path = tmp_path / "reg.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_get_dataset_summary_shape(classification_csv):
    summary = get_dataset_summary(classification_csv, "survived")
    assert summary["rows"] == 30
    assert summary["target"] == "survived"
    assert summary["n_unique_targets"] == 2
    assert "sex" in summary["features"]
    assert summary["missing_values"] == 0


def test_saved_model_predicts_on_raw_text_and_missing_values(tmp_path):
    df = pd.DataFrame({"colour": ["red", "blue"] * 20, "size": [1, 2] * 20, "label": ["yes", "no"] * 20})
    path = tmp_path / "text.csv"
    df.to_csv(path, index=False)
    X, y = load_and_preprocess(str(path), "label")
    for name in ("LogisticRegression", "XGBoost"):
        artifact, _ = train_model("rawtest", name, {}, X, y, "classification")
        raw = pd.DataFrame({"colour": ["red", "never-seen", None], "size": [1, None, 2]})
        predicted = joblib.load(artifact).predict(raw)
        assert set(predicted) <= {"yes", "no"}
        assert predicted[0] == "yes"


def test_holdout_is_disjoint_repeatable_and_skipped_when_tiny():
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([0, 1] * 50)
    train, test, _, _ = split_holdout(X, y, "classification")
    assert len(test) == 20 and not set(train["a"]) & set(test["a"])
    assert list(split_holdout(X, y, "classification")[1]["a"]) == list(test["a"])
    assert split_holdout(X.head(10), y.head(10), "classification")[1] is None


def test_finalize_scores_holdout_and_keeps_model_usable(regression_csv):
    X, y = load_and_preprocess(regression_csv, "target")
    X_train, _, y_train, _ = split_holdout(X, y, "regression")
    artifact, _ = train_model("finaltest", "Ridge", {}, X_train, y_train, "regression")
    assert finalize_model(artifact, regression_csv, "target", "regression") > 0.9
    assert len(joblib.load(artifact).predict(X)) == len(X)


def test_train_model_classification_returns_valid_metrics(classification_csv):
    X, y = load_and_preprocess(classification_csv, "survived")
    artifact_path, metrics = train_model("testrun", "LogisticRegression", {}, X, y, "classification")
    assert artifact_path is not None
    assert 0.0 <= metrics["cv_mean"] <= 1.0
    assert metrics["scoring"] == "f1_weighted"


def test_train_model_regression_returns_valid_metrics(regression_csv):
    X, y = load_and_preprocess(regression_csv, "target")
    artifact_path, metrics = train_model("testrun", "Ridge", {}, X, y, "regression")
    assert artifact_path is not None
    assert metrics["scoring"] == "r2"


def test_train_model_unsupported_name_returns_none():
    import pandas as pd
    X = pd.DataFrame({"a": [1, 2, 3, 4, 5] * 4})
    y = pd.Series([0, 1, 0, 1, 0] * 4)
    artifact_path, metrics = train_model("testrun", "NotARealModel", {}, X, y, "classification")
    assert artifact_path is None
    assert metrics == {}


def test_train_model_ignores_unknown_hyperparameters(classification_csv):
    X, y = load_and_preprocess(classification_csv, "survived")
    # 'not_a_real_param' should be silently dropped, not crash
    artifact_path, metrics = train_model(
        "testrun", "RandomForest", {"n_estimators": 10, "not_a_real_param": 99}, X, y, "classification"
    )
    assert artifact_path is not None
