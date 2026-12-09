import sys
sys.path.append("..")

import streamlit as st
import pandas as pd
import json
import sqlite3
import matplotlib.pyplot as plt
from pathlib import Path

from config import DB_PATH
from storage.database import init_db, get_run_models

st.set_page_config(page_title="Refinery", page_icon="🔥", layout="wide")

st.title("🔥 Refinery — LLM-Driven AutoML")
st.caption("Point it at your data. It finds the best model. You own the result.")

# ── Sidebar: Run a new job ──────────────────────────────────────────────────
st.sidebar.header("Start a New Run")

uploaded = st.sidebar.file_uploader("Upload your CSV", type=["csv"])
target_col = st.sidebar.text_input("Target column name", placeholder="e.g. survived, price, churn")

if st.sidebar.button("🚀 Run Refinery", disabled=not (uploaded and target_col)):
    # Save uploaded file temporarily
    tmp_path = Path("tmp_upload.csv")
    tmp_path.write_bytes(uploaded.read())

    st.sidebar.info("Running... this may take a few minutes.")

    # Import here to avoid loading heavy deps on startup
    import sys, os
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from agent.orchestrator import run_forge

    with st.spinner("Refinery is thinking..."):
        result = run_forge(str(tmp_path), target_col, verbose=False)

    st.sidebar.success(f"Done! Best model: **{result['best_model']}** (score: {result['best_score']:.4f})")
    tmp_path.unlink(missing_ok=True)
    st.rerun()

# ── Main: Show all past runs ────────────────────────────────────────────────
init_db()

try:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    runs = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
    conn.close()
except Exception:
    runs = []

if not runs:
    st.info("No runs yet. Upload a CSV and click Run Refinery to get started.")
else:
    for run in runs:
        with st.expander(f"Run {run['run_id']} — Best: {run['best_model'] or 'in progress'} | Score: {run['best_score'] or '—'}", expanded=False):
            col1, col2 = st.columns(2)
            col1.metric("Task Type", run["task_type"] or "—")
            col1.metric("Target Column", run["target_column"])
            col2.metric("Status", run["status"])
            col2.metric("Best Score", f"{run['best_score']:.4f}" if run["best_score"] else "—")

            # Show all models trained in this run
            models = get_run_models(run["run_id"])
            if models:
                st.subheader("All Models Trained")
                rows = []
                for m in models:
                    metrics = json.loads(m["metrics"])
                    rows.append({
                        "Model": m["model_name"],
                        "CV Mean": round(metrics.get("cv_mean", 0), 4),
                        "CV Std": round(metrics.get("cv_std", 0), 4),
                        "Scoring": metrics.get("scoring", "—"),
                    })
                df = pd.DataFrame(rows).sort_values("CV Mean", ascending=False)
                st.dataframe(df, use_container_width=True)

                # Show plots if available
                st.subheader("Training Plots")
                cols = st.columns(min(len(models), 3))
                for i, m in enumerate(models):
                    plot_path = Path(m["artifact_path"].replace(".pkl", "_cv.png")) if m["artifact_path"] else None
                    if plot_path and plot_path.exists():
                        cols[i % 3].image(str(plot_path), caption=m["model_name"])
