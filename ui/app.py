import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import json
import sqlite3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import DB_PATH, ARTIFACTS_DIR
from storage.database import init_db, get_run_models

# ── Page config ────────────────────────────────────────────────────────────

st.set_page_config(page_title="Refinery", page_icon="⚗️", layout="wide")

# ── Palette (dataviz-validated, light mode) ────────────────────────────────

BLUE    = "#257de0"
ORANGE  = "#f47230"
AQUA    = "#00b894"
YELLOW  = "#f2a600"
MAGENTA = "#ee7fac"
GREEN   = "#008a17"
SURFACE = "#ffffff"
TEXT_1  = "#191919"
TEXT_2  = "#666666"
BORDER  = "#e5e5e5"

SERIES_COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]

# ── Custom CSS ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Clean typography */
    .block-container { padding-top: 2rem; }
    h1 { font-weight: 700; letter-spacing: -0.02em; color: #191919; }
    h2 { font-weight: 600; font-size: 1.25rem; color: #191919; margin-top: 1.5rem; }
    h3 { font-weight: 600; font-size: 1.1rem; color: #191919; }

    /* Stat tile styling */
    .stat-card {
        background: #fafafa;
        border: 1px solid #e5e5e5;
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        text-align: center;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #191919;
        line-height: 1.2;
    }
    .stat-label {
        font-size: 0.8rem;
        font-weight: 500;
        color: #666666;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.25rem;
    }

    /* Run card */
    .run-header {
        font-size: 0.85rem;
        font-weight: 500;
        color: #666666;
    }
    .run-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #191919;
    }

    /* Status badge */
    .badge-done {
        display: inline-block;
        background: #e8f5e9;
        color: #2e7d32;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 12px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .badge-running {
        display: inline-block;
        background: #fff3e0;
        color: #e65100;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 10px;
        border-radius: 12px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #fafafa; }
    [data-testid="stSidebar"] h2 { font-size: 1rem; }

    /* Hide default streamlit footer */
    footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ── Helper: stat tile ──────────────────────────────────────────────────────

def stat_tile(label: str, value: str):
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Helper: model comparison bar chart (horizontal bars, one hue) ──────────

def plot_model_comparison(models_data: list[dict], scoring: str):
    """Horizontal bar chart: models ranked by CV mean score."""
    df = pd.DataFrame(models_data).sort_values("cv_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(8, max(2.5, len(df) * 0.6)))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    bars = ax.barh(
        df["model"], df["cv_mean"],
        height=0.55,
        color=BLUE,
        edgecolor=SURFACE,
        linewidth=0.5,
        zorder=2,
    )

    # Round the data-end of each bar
    for bar in bars:
        bar.set_capstyle("round")

    # Error bars for CV std
    if "cv_std" in df.columns:
        ax.errorbar(
            df["cv_mean"], df["model"], xerr=df["cv_std"],
            fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=3, capthick=1, zorder=3,
        )

    # Direct labels on bars
    for i, (val, name) in enumerate(zip(df["cv_mean"], df["model"])):
        ax.text(val - 0.01, i, f"{val:.4f}", va="center", ha="right",
                fontsize=10, fontweight="600", color="white", zorder=4)

    # Minimal axes
    ax.set_xlabel(scoring.replace("_", " ").title(), fontsize=10, color=TEXT_2)
    ax.tick_params(axis="y", labelsize=10, colors=TEXT_1, length=0)
    ax.tick_params(axis="x", labelsize=9, colors=TEXT_2, length=0)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(axis="x", color=BORDER, linewidth=0.5, zorder=0)

    fig.tight_layout()
    return fig


# ── Helper: CV fold chart (one model, its 5 fold scores) ──────────────────

def plot_cv_folds(scores: list[float], model_name: str, scoring: str):
    """Bar chart of per-fold CV scores with mean line."""
    fig, ax = plt.subplots(figsize=(4, 2.8))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    x = range(len(scores))
    ax.bar(x, scores, color=BLUE, width=0.6, zorder=2, edgecolor=SURFACE, linewidth=0.5)

    mean = np.mean(scores)
    ax.axhline(mean, color=ORANGE, linewidth=1.5, linestyle="--", zorder=3)
    ax.text(len(scores) - 0.5, mean + 0.005, f"mean {mean:.3f}",
            fontsize=8, color=ORANGE, fontweight="600", ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i+1}" for i in x], fontsize=8, color=TEXT_2)
    ax.set_ylabel(scoring, fontsize=8, color=TEXT_2)
    ax.tick_params(axis="y", labelsize=8, colors=TEXT_2, length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.set_title(model_name, fontsize=10, fontweight="600", color=TEXT_1, pad=8)
    fig.tight_layout()
    return fig


# ── Database queries ───────────────────────────────────────────────────────

def get_all_runs():
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def get_agent_steps(run_id: str):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM agent_steps WHERE run_id = ? ORDER BY created_at", (run_id,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


# ── Sidebar: New run ──────────────────────────────────────────────────────

st.sidebar.markdown("## New Run")

uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
if uploaded:
    st.sidebar.caption(f"{uploaded.name}")

target_col = st.sidebar.text_input("Target column", placeholder="e.g. survived, price")

run_btn = st.sidebar.button("Run Refinery", disabled=not (uploaded and target_col), use_container_width=True)

if run_btn:
    tmp_path = Path("tmp_upload.csv")
    tmp_path.write_bytes(uploaded.read())

    from agent.orchestrator import run_forge
    with st.spinner("Agent is working..."):
        result = run_forge(str(tmp_path), target_col, verbose=False)

    st.sidebar.success(f"Best: {result['best_model']} ({result['best_score']:.4f})")
    tmp_path.unlink(missing_ok=True)
    st.rerun()


# ── Main layout ────────────────────────────────────────────────────────────

init_db()
runs = get_all_runs()

# Title row
st.markdown("# Refinery")
st.markdown(f"<p style='color:{TEXT_2}; margin-top:-0.8rem; font-size:0.95rem;'>"
            "Autonomous ML model selection and training</p>", unsafe_allow_html=True)

# KPI stat tiles
completed = [r for r in runs if r["status"] == "done"]
total_models = sum(len(get_run_models(r["run_id"])) for r in completed) if completed else 0
best_run = max(completed, key=lambda r: r["best_score"] or 0) if completed else None

k1, k2, k3, k4 = st.columns(4)
with k1:
    stat_tile("Total Runs", str(len(runs)))
with k2:
    stat_tile("Models Trained", str(total_models))
with k3:
    stat_tile("Best Score", f"{best_run['best_score']:.4f}" if best_run else "—")
with k4:
    stat_tile("Best Model", best_run["best_model"] if best_run else "—")

st.markdown("<br>", unsafe_allow_html=True)

# ── Run list ──────────────────────────────────────────────────────────────

if not runs:
    st.info("No runs yet. Upload a CSV in the sidebar to get started.")
else:
    st.markdown("## Run History")

    for run in runs:
        run_id = run["run_id"]
        status = run["status"] or "running"
        badge = "badge-done" if status == "done" else "badge-running"
        score_str = f"{run['best_score']:.4f}" if run["best_score"] else "—"
        best = run["best_model"] or "—"
        target = run["target_column"]
        ds = Path(run["dataset_path"]).stem if run["dataset_path"] else "—"

        with st.expander(f"{ds}  ·  target: {target}  ·  best: {best} ({score_str})", expanded=False):
            # Header row
            h1, h2, h3, h4 = st.columns([1.5, 1, 1, 1])
            h1.markdown(f"**Run** `{run_id}`")
            h2.markdown(f"**Task** {run['task_type'] or '—'}")
            h3.markdown(f"**Target** `{target}`")
            h4.markdown(f'<span class="{badge}">{status}</span>', unsafe_allow_html=True)

            # Models for this run
            models = get_run_models(run_id)
            if not models:
                st.caption("No models trained yet.")
                continue

            models_data = []
            for m in models:
                metrics = json.loads(m["metrics"])
                models_data.append({
                    "model": m["model_name"],
                    "cv_mean": metrics.get("cv_mean", 0),
                    "cv_std": metrics.get("cv_std", 0),
                    "scoring": metrics.get("scoring", "—"),
                    "artifact": m["artifact_path"],
                })

            scoring = models_data[0]["scoring"] if models_data else "score"

            # Model comparison chart + table side by side
            chart_col, table_col = st.columns([1.2, 1])

            with chart_col:
                st.markdown("#### Model Comparison")
                fig = plot_model_comparison(models_data, scoring)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            with table_col:
                st.markdown("#### Results")
                df = pd.DataFrame(models_data)[["model", "cv_mean", "cv_std", "scoring"]]
                df.columns = ["Model", "CV Mean", "CV Std", "Metric"]
                df = df.sort_values("CV Mean", ascending=False).reset_index(drop=True)
                df["CV Mean"] = df["CV Mean"].apply(lambda x: f"{x:.4f}")
                df["CV Std"] = df["CV Std"].apply(lambda x: f"±{x:.4f}")
                st.dataframe(df, use_container_width=True, hide_index=True)

                # Best model download
                best_model_data = max(models_data, key=lambda x: x["cv_mean"])
                artifact = Path(best_model_data["artifact"])
                if artifact.exists():
                    st.download_button(
                        f"Download {best_model_data['model']} (.pkl)",
                        data=artifact.read_bytes(),
                        file_name=artifact.name,
                        mime="application/octet-stream",
                        use_container_width=True,
                    )

            # Agent decision log
            steps = get_agent_steps(run_id)
            if steps:
                st.markdown("#### Agent Decision Log")
                for s in steps:
                    st.markdown(f"**{s['step']}** — {s['summary']}")

st.markdown("---")
st.markdown(f"<p style='text-align:center; color:{TEXT_2}; font-size:0.8rem;'>"
            "Refinery AutoML — github.com/Sanjeeth-Prakash/Refinery-AutoML</p>",
            unsafe_allow_html=True)
