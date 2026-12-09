# Refinery AutoML

[![Live Demo](https://img.shields.io/badge/demo-live-brightgreen.svg)](https://refinery-automl.streamlit.app)
[![Tests](https://github.com/Sanjeeth-Prakash/Refinery-AutoML/actions/workflows/tests.yml/badge.svg)](https://github.com/Sanjeeth-Prakash/Refinery-AutoML/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)

An LLM-driven AutoML agent that autonomously selects, trains, compares, and tunes machine learning models on any CSV dataset — no data science expertise required.

**[Try it live →](https://refinery-automl.streamlit.app)**

---

## Dashboard

![Refinery dashboard overview](docs/dashboard.png)

Every run is persisted and browsable — filter by status, sort by score, drill into any run to see the full model comparison chart, cross-validation results, agent decision log, and download the trained `.pkl` artifact.

![Model comparison chart and results](docs/dashboard-detail.png)

The model comparison chart shows each algorithm's best cross-validation score, with the winner highlighted. If the agent retrains a model multiple times while tuning hyperparameters, only its best attempt is plotted — the full attempt count stays in the results table.

```bash
streamlit run ui/app.py
```

---

## How it works

```mermaid
flowchart TD
    A[CSV Dataset] --> B[main.py CLI]
    B --> C[orchestrator.py\nLLM Agent Loop]

    C --> D{LLM Decision\nGemini / GPT-OSS 120B}

    D -->|tool call| E[tool_get_dataset_summary\nRows · Columns · Types · Missing]
    D -->|tool call| F[tool_train_model\nTrain + 5-fold CV + Save .pkl]
    D -->|tool call| G[tool_compare_models\nRanked leaderboard]
    D -->|tool call| H[tool_log_step\nDecision audit trail]

    E --> D
    F --> I[ml/trainer.py\nsklearn Pipeline + CV]
    I --> J[artifacts/\n.pkl + CV plot]
    I --> D
    G --> D
    H --> D

    D -->|no more tool calls| K[Final Report\nBest model · Score · Artifact path]

    C --> L[key_pool.py\nMulti-key rotation]
    C --> M[compactor.py\nContext compression]
    K --> N[storage/database.py\nSQLite — runs · models · steps]
```

---

## Architecture

```mermaid
graph LR
    subgraph Input
        A[CSV File]
    end

    subgraph Agent Layer
        B[Orchestrator\nAgent Loop]
        C[Key Pool\nRate-limit rotation]
        D[Compactor\nContext compression]
    end

    subgraph ML Layer
        E[Trainer\nsklearn + XGBoost]
        F[Artifacts\n.pkl + plots]
    end

    subgraph Storage
        G[SQLite DB\nAll runs persisted]
    end

    subgraph UI
        H[Streamlit\nDashboard]
    end

    A --> B
    B <--> C
    B <--> D
    B --> E
    E --> F
    E --> G
    H --> G
```

---

## What the agent does

Traditional AutoML brute-forces every algorithm. Refinery uses an LLM as the reasoning layer:

1. **Reads** dataset stats — rows, features, types, missing values
2. **Decides** which algorithms to try based on data characteristics
3. **Trains** each model using 5-fold cross-validation
4. **Compares** results and identifies the winner
5. **Tunes** the best model's hyperparameters
6. **Rejects** tuned variants that perform worse than the baseline
7. **Saves** the final deployable Pipeline as a `.pkl`

---

## Supported algorithms

| Task | Algorithms |
|---|---|
| Classification | LogisticRegression, RandomForest, GradientBoosting, XGBoost, KNN, SVM |
| Regression | Ridge, RandomForest, GradientBoosting, XGBoost, SVM |

---

## Benchmark

| Dataset | Rows | Task | Best Model | CV Score |
|---|---|---|---|---|
| Titanic | 50 | Classification | XGBoost | F1 = 0.9192 |
| Iris | 150 | Classification | GradientBoosting | F1 = 0.9666 |
| Wine | 178 | Classification | LogisticRegression | F1 = 0.9889 |
| Breast Cancer | 569 | Classification | LogisticRegression | F1 = 0.9806 |
| Diabetes | 442 | Regression | Ridge | R² = 0.4823 |
| California Housing | 200 | Regression | Ridge | R² = 0.5538 |

Reproduce with `python benchmark/run_all.py`.

---

## Quick start

```bash
git clone https://github.com/Sanjeeth-Prakash/Refinery-AutoML.git
cd Refinery-AutoML
pip install -r requirements.txt
cp .env.example .env   # add your API keys
```

```bash
# Run on any CSV
python main.py --data your_dataset.csv --target your_target_column

# Launch dashboard
streamlit run ui/app.py
```

### API keys (both free)

```env
# Groq — console.groq.com (1000 req/day, 1000 RPM)
GROQ_API_KEYS=key1,key2,key3

# Gemini — aistudio.google.com (1500 req/day, 15 RPM)
GEMINI_API_KEYS=key1,key2

# Pick provider
LLM_PROVIDER=groq
```

Multiple keys are automatically rotated. Rate-limited keys go on cooldown; the pool switches to the next key instantly.

---

## Project structure

```
Refinery-AutoML/
├── agent/
│   ├── orchestrator.py   # LLM agent loop (Groq + Gemini)
│   ├── key_pool.py       # Multi-key rotation with per-key cooldowns
│   ├── prompts.py        # System prompt and compaction prompt
│   └── compactor.py      # Token counting and history compression
├── ml/
│   └── trainer.py        # sklearn Pipeline · 5-fold CV · plot generation
├── storage/
│   └── database.py       # SQLite schema and query helpers
├── ui/
│   └── app.py            # Streamlit dashboard
├── benchmark/
│   └── datasets/         # Sample CSV files
├── config.py             # Central settings loaded from .env
├── main.py               # CLI entry point
└── requirements.txt
```

---

## Tech stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini (google-genai) · OpenAI GPT-OSS 120B (Groq) |
| ML | scikit-learn · XGBoost |
| Persistence | SQLite · joblib |
| UI | Streamlit |
| Language | Python 3.11+ |

---

## License

MIT — see [LICENSE](LICENSE)
