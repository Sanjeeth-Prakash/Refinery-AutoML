import threading

import storage.database as db
from agent import orchestrator


def test_parallel_runs_keep_their_own_dataset(tmp_path):
    seen, barrier = {}, threading.Barrier(2)

    def run(name):
        path = tmp_path / f"{name}.csv"
        path.write_text(f"{name},y\n1,0\n")
        orchestrator._run_context.set({"run_id": name, "dataset_path": str(path), "target_column": "y"})
        barrier.wait()
        seen[name] = orchestrator.tool_get_dataset_summary()["features"]

    threads = [threading.Thread(target=run, args=(n,)) for n in ("alice", "bob")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"alice": ["alice"], "bob": ["bob"]}


def test_old_database_gains_new_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "old.db")
    conn = db.get_connection()
    conn.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY, run_id TEXT UNIQUE, dataset_path TEXT, task_type TEXT, "
                 "target_column TEXT, status TEXT, best_model TEXT, best_score REAL, created_at TEXT, updated_at TEXT)")
    conn.commit()
    conn.close()
    db.init_db()
    db.save_run("r1", "a.csv", "unknown", "y", "me")
    db.set_holdout_score("r1", 0.5)
    conn = db.get_connection()
    row = conn.execute("SELECT owner, holdout_score FROM runs").fetchone()
    conn.close()
    assert (row["owner"], row["holdout_score"]) == ("me", 0.5)
