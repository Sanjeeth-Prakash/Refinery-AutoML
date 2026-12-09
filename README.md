# Refinery 🔬

**An LLM-driven AutoML agent that autonomously selects, trains, compares, and tunes machine learning models on any CSV dataset.**

No data science knowledge required. Drop a CSV, point to the target column, and Refinery's AI agent figures out the rest.

---

## Demo

```
$ python main.py --data titanic.csv --target survived

[PROVIDER] Using GROQ
[KEY POOL] 2/2 keys active loaded.

--- Turn 1 ---  [TOOL] tool_get_dataset_summary → 50 rows, 6 features
--- Turn 2 ---  [TOOL] tool_train_model → LogisticRegression   F1: 0.858
--- Turn 4 ---  [TOOL] tool_train_model → RandomForest         F1: 0.873
--- Turn 5 ---  [TOOL] tool_train_model → GradientBoosting     F1: 0.834
--- Turn 6 ---  [TOOL] tool_train_model → XGBoost              F1: 0.919 ← best
--- Turn 7 ---  [TOOL] tool_compare_models → XGBoost wins
--- Turn 8-9 -- [TOOL] tool_train_model → XGBoost (tuned)     F1: 0.899 ← rejected
--- Turn 11 --- [AGENT DONE] Final report generated

Best Model   : XGBoost  (F1 = 0.919)
Artifact     : artifacts/f1e2994e_XGBoost.pkl
Total tokens : 16,036
```

---

## What makes this different from AutoML tools like AutoSklearn or H2O?

Traditional AutoML tools use brute-force search — they try every combination of algorithms and hyperparameters.

**Refinery uses an LLM as the decision-making brain.** The agent:
- Reads the dataset statistics and *reasons* about which algorithms are likely to work best
- Explains *why* it chose each algorithm (small dataset → simpler models first)
- Adapts its strategy based on results (if XGBoost wins, tune XGBoost)
- Knows when to stop (tuned variants were worse → keep the baseline)

This mirrors how an experienced data scientist actually works, not a grid search.

---

## Architecture

```
CSV Input
    │
    ▼
main.py (CLI)
    │
    ▼
agent/orchestrator.py          ← LLM agent loop (up to 20 turns)
    │   ├── agent/key_pool.py  ← Multi-key rotation (stack free tier limits)
    │   ├── agent/prompts.py   ← System prompt & compaction prompt
    │   └── agent/compactor.py ← Context compression when history gets long
    │
    ├── ml/trainer.py          ← Actual ML training (sklearn Pipeline + CV)
    │
    └── storage/database.py    ← SQLite persistence (every run saved)
            │
            ▼
        artifacts/             ← .pkl model files + CV score plots
        refinery.db            ← Run history
```

---

## Features

- **LLM-driven decisions** — GPT-OSS 120B (via Groq) or Gemini decide which models to try and why
- **Multi-key rotation** — Feed in multiple API keys; the pool rotates automatically and handles rate limits
- **Persistent runs** — Every experiment saved to SQLite with metrics, params, artifact paths
- **Auto hyperparameter tuning** — Agent tunes the best model and keeps the result only if it improves
- **Context compaction** — Long agent histories are compressed so the token window never overflows
- **Deployable artifacts** — Best model saved as a `.pkl` scikit-learn Pipeline, ready for `predict()`
- **CV plots** — Per-fold cross-validation bar charts saved for every model

---

## Supported Algorithms

| Task | Algorithms |
|---|---|
| Classification | LogisticRegression, RandomForest, GradientBoosting, XGBoost, KNN, SVM |
| Regression | Ridge, RandomForest, GradientBoosting, XGBoost, SVM |

---

## Quick Start

### 1. Clone & install
```bash
git clone https://github.com/Sanjeeth-Prakash/Refinery.git
cd Refinery
pip install -r requirements.txt
```

### 2. Add API keys
```bash
# Copy the example env file
cp .env.example .env
# Edit .env and add your keys
```

```env
# Get free keys at: console.groq.com (1000 req/day)
GROQ_API_KEYS=your_key_1,your_key_2

# Or use Gemini (free at aistudio.google.com, 1500 req/day)
GEMINI_API_KEYS=your_gemini_key

# Pick your provider
LLM_PROVIDER=groq
```

### 3. Run on any CSV
```bash
python main.py --data your_dataset.csv --target your_target_column
```

### 4. Launch the dashboard
```bash
streamlit run ui/app.py
```

---

## Results on Benchmark Datasets

| Dataset | Task | Best Model | Score |
|---|---|---|---|
| Titanic (50 rows) | Classification | XGBoost | F1 = 0.919 |

*More benchmarks coming — contributions welcome.*

---

## Project Structure

```
Refinery/
├── agent/
│   ├── orchestrator.py   # Main LLM agent loop
│   ├── key_pool.py       # Multi-key rotation with per-key cooldowns
│   ├── prompts.py        # System prompt and compaction prompt
│   ├── compactor.py      # Token counting and history compression
│   └── tools.py          # Legacy tool schemas
├── ml/
│   └── trainer.py        # sklearn Pipeline training + CV + plot generation
├── storage/
│   └── database.py       # SQLite schema and query helpers
├── ui/
│   └── app.py            # Streamlit dashboard
├── benchmark/
│   └── datasets/         # Sample CSV datasets
├── artifacts/            # Saved .pkl models and CV plots (git-ignored)
├── config.py             # Central settings (loaded from .env)
├── main.py               # CLI entry point
└── requirements.txt
```

---

## Tech Stack

- **LLM**: Google Gemini (via google-genai) / OpenAI GPT-OSS 120B (via Groq)
- **ML**: scikit-learn, XGBoost
- **Persistence**: SQLite + joblib
- **UI**: Streamlit
- **Language**: Python 3.11+

---

## Built by

[Sanjeeth Prakash](https://github.com/Sanjeeth-Prakash) — Final year B.Tech IT, PSG College of Technology
