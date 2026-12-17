import sqlite3
import json
from datetime import datetime
from pathlib import Path
from config import DB_PATH


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT UNIQUE NOT NULL,
            dataset_path TEXT,
            task_type TEXT,          -- classification / regression
            target_column TEXT,
            status TEXT DEFAULT 'running',
            best_model TEXT,
            best_score REAL,
            created_at TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            model_name TEXT,
            params TEXT,             -- JSON
            metrics TEXT,            -- JSON
            artifact_path TEXT,
            plot_path TEXT,
            trained_at TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS agent_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            step TEXT,
            summary TEXT,
            tokens_used INTEGER,
            created_at TEXT
        );
    """)
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
    for column, kind in (("owner", "TEXT"), ("holdout_score", "REAL")):
        if column not in existing:
            conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {kind}")
    conn.commit()
    conn.close()


def save_run(run_id: str, dataset_path: str, task_type: str, target_column: str, owner: str | None = None):
    conn = get_connection()
    now = datetime.now().isoformat()
    conn.execute(
        "INSERT OR IGNORE INTO runs (run_id, dataset_path, task_type, target_column, created_at, updated_at, owner) VALUES (?,?,?,?,?,?,?)",
        (run_id, dataset_path, task_type, target_column, now, now, owner)
    )
    conn.commit()
    conn.close()


def save_model(run_id: str, model_name: str, params: dict, metrics: dict, artifact_path: str, plot_path: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO models (run_id, model_name, params, metrics, artifact_path, plot_path, trained_at) VALUES (?,?,?,?,?,?,?)",
        (run_id, model_name, json.dumps(params), json.dumps(metrics), artifact_path, plot_path, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def get_run_models(run_id: str):
    conn = get_connection()
    rows = conn.execute("SELECT * FROM models WHERE run_id = ?", (run_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_task_type(run_id: str, task_type: str):
    conn = get_connection()
    conn.execute(
        "UPDATE runs SET task_type=?, updated_at=? WHERE run_id=? AND task_type='unknown'",
        (task_type, datetime.now().isoformat(), run_id)
    )
    conn.commit()
    conn.close()


def update_best_model(run_id: str, model_name: str, score: float):
    conn = get_connection()
    conn.execute(
        "UPDATE runs SET best_model=?, best_score=?, status='done', updated_at=? WHERE run_id=?",
        (model_name, score, datetime.now().isoformat(), run_id)
    )
    conn.commit()
    conn.close()


def log_step(run_id: str, step: str, summary: str, tokens_used: int = 0):
    conn = get_connection()
    conn.execute(
        "INSERT INTO agent_steps (run_id, step, summary, tokens_used, created_at) VALUES (?,?,?,?,?)",
        (run_id, step, summary, tokens_used, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def set_holdout_score(run_id: str, score: float | None):
    conn = get_connection()
    conn.execute("UPDATE runs SET holdout_score=? WHERE run_id=?", (score, run_id))
    conn.commit()
    conn.close()
