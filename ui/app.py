import sys
import os
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import json
import sqlite3
import tempfile
import uuid
from html import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DB_PATH
from storage.database import init_db, get_run_models

st.set_page_config(page_title="Refinery", page_icon=None, layout="wide", initial_sidebar_state="expanded")

# ── Palette — grayscale-first, one accent ──────────────────────────────────

INK       = "#1a1a1a"
INK_SOFT  = "#5c5c5c"
INK_FAINT = "#8a8a8a"
LINE      = "#e3e3e3"
LINE_SOFT = "#eeeeee"
SURFACE   = "#ffffff"
CANVAS    = "#fafafa"
ACCENT    = "#2563eb"     # single accent, used sparingly
ACCENT_SOFT = "#eff4fe"
GOOD      = "#16794f"
GOOD_SOFT = "#e9f7ef"

SERIES_GRAY = ["#1a1a1a", "#5c5c5c", "#8a8a8a", "#b8b8b8", "#d4d4d4", "#e3e3e3"]

for mpl_key in ["font.family"]:
    plt.rcParams[mpl_key] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Inter", "Segoe UI", "Helvetica", "Arial"]
plt.rcParams["axes.edgecolor"] = LINE
plt.rcParams["text.color"] = INK
plt.rcParams["axes.labelcolor"] = INK_SOFT
plt.rcParams["xtick.color"] = INK_SOFT
plt.rcParams["ytick.color"] = INK_SOFT

# ── CSS ──────────────────────────────────────────────────────────────────

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}}

.stApp {{
    background-color: {SURFACE} !important;
}}

[data-testid="stToolbar"] {{ visibility: hidden; }}
.stAppDeployButton {{ display: none; }}

.block-container {{
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}}

/* kill default chrome */
footer {{ visibility: hidden; }}
.stDeployButton {{ display: none; }}
#MainMenu {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* ── Topbar ── */
.rf-topbar {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid {LINE};
    padding-bottom: 14px;
    margin-bottom: 24px;
}}
.rf-wordmark {{
    font-size: 15px;
    font-weight: 600;
    color: {INK};
    letter-spacing: -0.01em;
}}
.rf-wordmark span {{ color: {INK_FAINT}; font-weight: 400; margin-left: 8px; font-size: 13px; }}
.rf-env {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: {INK_FAINT};
    letter-spacing: 0.02em;
}}

/* ── KPI row — dense, Stripe-style, no cards ── */
.rf-kpi-row {{
    display: flex;
    border: 1px solid {LINE};
    border-radius: 6px;
    overflow: hidden;
    margin-bottom: 28px;
    background: {SURFACE};
}}
.rf-kpi {{
    flex: 1;
    padding: 14px 20px;
    border-right: 1px solid {LINE};
}}
.rf-kpi:last-child {{ border-right: none; }}
.rf-kpi-label {{
    font-size: 11px;
    font-weight: 500;
    color: {INK_FAINT};
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}}
.rf-kpi-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px;
    font-weight: 500;
    color: {INK};
    line-height: 1.1;
}}
.rf-kpi-value.accent {{ color: {ACCENT}; }}

/* ── Section label ── */
.rf-section {{
    font-size: 12px;
    font-weight: 600;
    color: {INK_FAINT};
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 28px 0 10px 0;
}}

/* ── Run row table (real <table>, no markdown indent risk) ── */
table.rf-table {{
    width: 100%;
    border-collapse: collapse;
    border: 1px solid {LINE};
    border-radius: 6px;
    overflow: hidden;
    background: {SURFACE};
    font-size: 13px;
}}
table.rf-table thead th {{
    background: {CANVAS};
    font-size: 11px;
    font-weight: 600;
    color: {INK_FAINT};
    text-transform: uppercase;
    letter-spacing: 0.04em;
    text-align: left;
    padding: 9px 16px;
    border-bottom: 1px solid {LINE};
}}
table.rf-table tbody td {{
    padding: 11px 16px;
    border-bottom: 1px solid {LINE_SOFT};
    color: {INK};
}}
table.rf-table tbody tr:last-child td {{ border-bottom: none; }}
table.rf-table tbody tr:hover {{ background: {CANVAS}; }}
.rf-cell-mono {{ font-family: 'JetBrains Mono', monospace; color: {INK_SOFT}; font-size: 12px; }}
.rf-cell-strong {{ font-weight: 500; color: {INK}; }}
.rf-cell-score {{ font-family: 'JetBrains Mono', monospace; font-weight: 600; color: {INK}; }}

.rf-dot {{
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    margin-right: 6px;
}}
.rf-dot.done {{ background: {GOOD}; }}
.rf-dot.running {{ background: {ACCENT}; }}
.rf-status-text {{ font-size: 12px; color: {INK_SOFT}; }}

/* ── Detail panel ── */
.rf-panel {{
    border: 1px solid {LINE};
    border-radius: 6px;
    background: {SURFACE};
    padding: 20px 24px;
    margin-top: -1px;
}}
.rf-panel-meta {{
    display: flex;
    gap: 28px;
    padding-bottom: 14px;
    margin-bottom: 14px;
    border-bottom: 1px solid {LINE_SOFT};
}}
.rf-meta-item {{ font-size: 12px; }}
.rf-meta-label {{ color: {INK_FAINT}; margin-right: 6px; }}
.rf-meta-val {{ color: {INK}; font-weight: 500; font-family: 'JetBrains Mono', monospace; }}

.rf-subhead {{
    font-size: 12px;
    font-weight: 600;
    color: {INK_SOFT};
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 10px;
}}

.rf-log-item {{
    padding: 8px 0;
    border-bottom: 1px solid {LINE_SOFT};
    font-size: 13px;
}}
.rf-log-item:last-child {{ border-bottom: none; }}
.rf-log-step {{ color: {INK}; font-weight: 500; }}
.rf-log-summary {{ color: {INK_SOFT}; margin-top: 2px; }}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: {CANVAS};
    border-right: 1px solid {LINE};
}}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.rf-side-title {{
    font-size: 11px;
    font-weight: 600;
    color: {INK_FAINT};
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 10px;
}}

/* Dataframe tightening */
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 6px; }}

/* Button */
.stButton button {{
    background: {INK};
    color: white;
    border: none;
    border-radius: 5px;
    font-weight: 500;
    font-size: 13px;
}}
.stButton button:hover {{ background: #000; color: white; }}

/* Native widgets — match design system */
.stSelectbox [data-baseweb="select"] > div,
.stTextInput input {{
    border-radius: 5px !important;
    border-color: {LINE} !important;
    font-size: 13px !important;
}}
.stTextInput input {{ background: {SURFACE}; }}
[data-testid="stFileUploaderDropzone"] {{
    border-radius: 6px;
    border: 1px dashed {LINE};
    background: {SURFACE};
}}
[data-testid="stFileUploaderDropzone"] button {{
    background: {SURFACE} !important;
    color: {INK} !important;
    border: 1px solid {LINE} !important;
}}
.stSelectbox label, .stTextInput label {{
    font-size: 12px !important;
    font-weight: 500 !important;
    color: {INK_SOFT} !important;
}}
hr {{ border-color: {LINE}; }}
</style>
""", unsafe_allow_html=True)


# ── Matplotlib: model comparison (horizontal bars, grayscale + accent on winner) ──

def plot_model_comparison(models_data: list[dict], scoring: str):
    df = pd.DataFrame(models_data).sort_values("cv_mean", ascending=True).reset_index(drop=True)
    n = len(df)
    fig, ax = plt.subplots(figsize=(7, max(1.8, n * 0.52)))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    colors = [ACCENT if i == n - 1 else "#c7c7c7" for i in range(n)]
    bars = ax.barh(df["model"], df["cv_mean"], height=0.5, color=colors, zorder=2)

    for i, (val, name) in enumerate(zip(df["cv_mean"], df["model"])):
        color = "white" if i == n - 1 else INK_SOFT
        ha, xpos = ("right", val - 0.012) if val > 0.15 else ("left", val + 0.012)
        ax.text(xpos, i, f"{val:.4f}", va="center", ha=ha, fontsize=9.5,
                fontweight="600" if i == n - 1 else "400", color=color if ha == "right" else INK, zorder=4)

    ax.set_xlabel(scoring.replace("_", " "), fontsize=9.5, color=INK_FAINT)
    ax.tick_params(axis="y", labelsize=10, length=0)
    ax.tick_params(axis="x", labelsize=8.5, length=0, colors=INK_FAINT)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.grid(axis="x", color=LINE_SOFT, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ── DB queries ───────────────────────────────────────────────────────────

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


init_db()

# Each browser session sees only its own runs. Set REFINERY_SHOW_ALL_RUNS=1 for local use.
owner = st.session_state.setdefault("owner", uuid.uuid4().hex)
runs = get_all_runs()
if os.getenv("REFINERY_SHOW_ALL_RUNS") != "1":
    runs = [r for r in runs if r["owner"] == owner]

# ── Sidebar ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="rf-side-title">New Run</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    target_col = st.text_input("Target column", placeholder="e.g. survived, price")
    run_btn = st.button("Run Refinery", disabled=not (uploaded and target_col), use_container_width=True)

    if run_btn:
        from agent.orchestrator import run_forge
        with tempfile.TemporaryDirectory() as tmp_dir, st.spinner("Agent is working..."):
            tmp_path = Path(tmp_dir) / "upload.csv"
            tmp_path.write_bytes(uploaded.getvalue())
            result = run_forge(str(tmp_path), target_col, verbose=False,
                               dataset_name=Path(uploaded.name).name, owner=owner)
        st.success(f"{result['best_model']} trained")
        st.rerun()

# ── Topbar ───────────────────────────────────────────────────────────────

st.markdown(f'<div class="rf-topbar"><div class="rf-wordmark">REFINERY <span>autonomous model selection</span></div><div class="rf-env">{len(runs)} RUNS LOGGED</div></div>', unsafe_allow_html=True)

# ── KPI row ──────────────────────────────────────────────────────────────

completed = [r for r in runs if r["status"] == "done"]
total_models = sum(len(get_run_models(r["run_id"])) for r in completed) if completed else 0
best_run = max(completed, key=lambda r: r["best_score"] or 0) if completed else None
avg_score = np.mean([r["best_score"] for r in completed if r["best_score"]]) if completed else None

avg_score_str = f"{avg_score:.3f}" if avg_score else "—"
top_performer = best_run["best_model"] if best_run else "—"
kpi_html = (
    '<div class="rf-kpi-row">'
    f'<div class="rf-kpi"><div class="rf-kpi-label">Total Runs</div><div class="rf-kpi-value">{len(runs)}</div></div>'
    f'<div class="rf-kpi"><div class="rf-kpi-label">Models Trained</div><div class="rf-kpi-value">{total_models}</div></div>'
    f'<div class="rf-kpi"><div class="rf-kpi-label">Avg Best Score</div><div class="rf-kpi-value">{avg_score_str}</div></div>'
    f'<div class="rf-kpi"><div class="rf-kpi-label">Top Performer</div><div class="rf-kpi-value accent">{top_performer}</div></div>'
    '</div>'
)
st.markdown(kpi_html, unsafe_allow_html=True)

# ── Run table ────────────────────────────────────────────────────────────

if not runs:
    st.markdown(f'<p style="color:{INK_FAINT}; font-size:13px;">No runs yet. Upload a CSV in the sidebar.</p>',
                unsafe_allow_html=True)
else:
    st.markdown('<div class="rf-section">Runs</div>', unsafe_allow_html=True)

    toolbar_col1, toolbar_col2, toolbar_col3 = st.columns([1.4, 1, 3])
    with toolbar_col1:
        status_filter = st.selectbox("Status", ["All", "Done", "Running"], label_visibility="collapsed")
    with toolbar_col2:
        sort_by = st.selectbox("Sort", ["Newest", "Best score"], label_visibility="collapsed")

    filtered_runs = runs
    if status_filter == "Done":
        filtered_runs = [r for r in runs if r["status"] == "done"]
    elif status_filter == "Running":
        filtered_runs = [r for r in runs if r["status"] != "done"]
    if sort_by == "Best score":
        filtered_runs = sorted(filtered_runs, key=lambda r: r["best_score"] or 0, reverse=True)

    row_cells = []
    for run in filtered_runs:
        ds = Path(run["dataset_path"]).stem if run["dataset_path"] else "—"
        score = f"{run['best_score']:.4f}" if run["best_score"] else "—"
        best = run["best_model"] or "—"
        status = run["status"] or "running"
        dot = "done" if status == "done" else "running"
        cell = f'<tr><td class="rf-cell-mono">{run["run_id"]}</td><td class="rf-cell-strong">{escape(ds)}</td><td class="rf-cell-mono">{escape(run["target_column"])}</td><td>{escape(best)}</td><td class="rf-cell-score">{score}</td><td><span class="rf-dot {dot}"></span><span class="rf-status-text">{status}</span></td></tr>'
        row_cells.append(cell)

    if row_cells:
        table_html = '<table class="rf-table"><thead><tr><th>RUN ID</th><th>DATASET</th><th>TARGET</th><th>BEST MODEL</th><th>CV SCORE</th><th>STATUS</th></tr></thead><tbody>' + "".join(row_cells) + '</tbody></table>'
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.markdown(f'<p style="color:{INK_FAINT}; font-size:13px; padding:20px 0;">No runs match this filter.</p>', unsafe_allow_html=True)

    # ── Detail selector ─────────────────────────────────────────────────

    st.markdown('<div class="rf-section">Run Detail</div>', unsafe_allow_html=True)
    options = {f"{r['run_id']} — {Path(r['dataset_path']).stem if r['dataset_path'] else '—'}": r["run_id"] for r in runs}
    selected_label = st.selectbox("Select run", list(options.keys()), label_visibility="collapsed")
    selected_id = options[selected_label]
    run = next(r for r in runs if r["run_id"] == selected_id)

    models = get_run_models(run["run_id"])

    holdout_str = f"{run['holdout_score']:.4f}" if run["holdout_score"] is not None else "—"
    dataset_name = Path(run['dataset_path']).name if run['dataset_path'] else '—'
    panel_meta_html = (
        '<div class="rf-panel"><div class="rf-panel-meta">'
        f'<div class="rf-meta-item"><span class="rf-meta-label">Run</span><span class="rf-meta-val">{run["run_id"]}</span></div>'
        f'<div class="rf-meta-item"><span class="rf-meta-label">Task</span><span class="rf-meta-val">{run["task_type"] or "—"}</span></div>'
        f'<div class="rf-meta-item"><span class="rf-meta-label">Target</span><span class="rf-meta-val">{escape(run["target_column"])}</span></div>'
        f'<div class="rf-meta-item"><span class="rf-meta-label">Dataset</span><span class="rf-meta-val">{escape(dataset_name)}</span></div>'
        f'<div class="rf-meta-item"><span class="rf-meta-label">Score on unseen rows</span><span class="rf-meta-val">{holdout_str}</span></div>'
        '</div>'
    )
    st.markdown(panel_meta_html, unsafe_allow_html=True)

    if models:
        all_attempts = []
        for m in models:
            metrics = json.loads(m["metrics"])
            all_attempts.append({
                "model": m["model_name"],
                "cv_mean": metrics.get("cv_mean", 0),
                "cv_std": metrics.get("cv_std", 0),
                "scoring": metrics.get("scoring", "—"),
                "artifact": m["artifact_path"],
            })
        scoring = all_attempts[0]["scoring"]

        # The agent may retrain the same model several times while tuning —
        # keep only each model's best attempt for the chart/table, but
        # remember how many attempts it took.
        best_by_model = {}
        attempt_counts = {}
        for a in all_attempts:
            attempt_counts[a["model"]] = attempt_counts.get(a["model"], 0) + 1
            if a["model"] not in best_by_model or a["cv_mean"] > best_by_model[a["model"]]["cv_mean"]:
                best_by_model[a["model"]] = a
        models_data = list(best_by_model.values())

        chart_col, table_col = st.columns([1.3, 1])
        with chart_col:
            st.markdown('<div class="rf-subhead">Model Comparison</div>', unsafe_allow_html=True)
            fig = plot_model_comparison(models_data, scoring)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with table_col:
            st.markdown('<div class="rf-subhead">Results</div>', unsafe_allow_html=True)
            df = pd.DataFrame(models_data)[["model", "cv_mean", "cv_std"]]
            df["attempts"] = df["model"].map(attempt_counts)
            df.columns = ["Model", "CV Mean", "CV Std", "Attempts"]
            df = df.sort_values("CV Mean", ascending=False).reset_index(drop=True)
            df["CV Mean"] = df["CV Mean"].apply(lambda x: f"{x:.4f}")
            df["CV Std"] = df["CV Std"].apply(lambda x: f"{x:.4f}")
            st.dataframe(df, use_container_width=True, hide_index=True)

            best_model_data = max(models_data, key=lambda x: x["cv_mean"])
            artifact = Path(best_model_data["artifact"])
            if artifact.exists():
                st.download_button(
                    f"Download {best_model_data['model']}.pkl",
                    data=artifact.read_bytes(),
                    file_name=artifact.name,
                    mime="application/octet-stream",
                    use_container_width=True,
                )

        steps = get_agent_steps(run["run_id"])
        if steps:
            st.markdown('<div class="rf-subhead" style="margin-top:20px;">Agent Decision Log</div>', unsafe_allow_html=True)
            log_items = [
                f'<div class="rf-log-item"><div class="rf-log-step">{escape(str(s["step"]))}</div><div class="rf-log-summary">{escape(str(s["summary"]))}</div></div>'
                for s in steps
            ]
            st.markdown("".join(log_items), unsafe_allow_html=True)
    else:
        st.markdown(f'<p style="color:{INK_FAINT}; font-size:13px;">No models trained yet.</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
