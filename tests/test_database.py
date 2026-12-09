import json
import sqlite3
import pytest
import storage.database as db


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    test_db_path = tmp_path / "test.db"
    monkeypatch.setattr(db, "DB_PATH", test_db_path)
    db.init_db()
    return test_db_path


def test_init_db_creates_tables(temp_db):
    conn = sqlite3.connect(temp_db)
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    conn.close()
    assert {"runs", "models", "agent_steps"}.issubset(tables)


def test_save_and_retrieve_run(temp_db):
    db.save_run("run1", "data.csv", "unknown", "target")
    conn = db.get_connection()
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", ("run1",)).fetchone()
    conn.close()
    assert row["dataset_path"] == "data.csv"
    assert row["status"] == "running"


def test_update_task_type_only_updates_when_unknown(temp_db):
    db.save_run("run1", "data.csv", "unknown", "target")
    db.update_task_type("run1", "classification")
    conn = db.get_connection()
    row = conn.execute("SELECT task_type FROM runs WHERE run_id = ?", ("run1",)).fetchone()
    conn.close()
    assert row["task_type"] == "classification"

    # Should not overwrite once already set
    db.update_task_type("run1", "regression")
    conn = db.get_connection()
    row = conn.execute("SELECT task_type FROM runs WHERE run_id = ?", ("run1",)).fetchone()
    conn.close()
    assert row["task_type"] == "classification"


def test_save_model_and_get_run_models(temp_db):
    db.save_run("run1", "data.csv", "classification", "target")
    db.save_model("run1", "XGBoost", {"n_estimators": 100}, {"cv_mean": 0.9}, "artifacts/x.pkl", "")
    models = db.get_run_models("run1")
    assert len(models) == 1
    assert models[0]["model_name"] == "XGBoost"
    assert json.loads(models[0]["metrics"])["cv_mean"] == 0.9


def test_update_best_model_marks_run_done(temp_db):
    db.save_run("run1", "data.csv", "classification", "target")
    db.update_best_model("run1", "XGBoost", 0.95)
    conn = db.get_connection()
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", ("run1",)).fetchone()
    conn.close()
    assert row["status"] == "done"
    assert row["best_model"] == "XGBoost"
    assert row["best_score"] == 0.95


def test_log_step_persists(temp_db):
    db.save_run("run1", "data.csv", "classification", "target")
    db.log_step("run1", "Train XGBoost", "Got F1 0.92", tokens_used=500)
    conn = db.get_connection()
    row = conn.execute("SELECT * FROM agent_steps WHERE run_id = ?", ("run1",)).fetchone()
    conn.close()
    assert row["step"] == "Train XGBoost"
    assert row["tokens_used"] == 500
