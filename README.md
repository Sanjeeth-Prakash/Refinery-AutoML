# Refinery AutoML

[![Live Demo](https://img.shields.io/badge/demo-live-brightgreen.svg)](https://refinery-automl.streamlit.app)
[![Tests](https://github.com/Sanjeeth-Prakash/Refinery-AutoML/actions/workflows/tests.yml/badge.svg)](https://github.com/Sanjeeth-Prakash/Refinery-AutoML/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)

LLM agent that selects, trains, compares, and tunes ML models on a CSV via tool-calling.

[Live demo](https://refinery-automl.streamlit.app)

---

## Dashboard

![Refinery dashboard overview](docs/dashboard.png)

Runs are persisted in SQLite and browsable — filter by status, sort by score, drill into a run for the model comparison chart, CV results, agent decision log, and `.pkl` download.

![Model comparison chart and results](docs/dashboard-detail.png)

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

1. Reads dataset stats — rows, features, types, missing values
2. Picks algorithms based on those stats
3. Trains each with 5-fold cross-validation
4. Compares results, picks the winner
5. Tunes the winner's hyperparameters
6. Keeps the tuned version only if it scores higher than the baseline
7. Saves the final Pipeline as a `.pkl`

---

## Supported algorithms

| Task | Algorithms |
|---|---|
| Classification | LogisticRegression, RandomForest, GradientBoosting, XGBoost, KNN, SVM |
| Regression | Ridge, RandomForest, GradientBoosting, XGBoost, SVM |

---

## Benchmark

| Dataset | Rows | Task | Best Model | Held-out score | CV score |
|---|---|---|---|---|---|
| Titanic (sample) | 50 | Classification | RandomForest | F1 = 0.792 | F1 = 0.899 |
| Iris | 150 | Classification | SVM | F1 = 0.967 | F1 = 0.983 |
| Wine | 178 | Classification | LogisticRegression | F1 = 1.000 | F1 = 0.993 |
| Breast Cancer | 569 | Classification | LogisticRegression | F1 = 0.982 | F1 = 0.982 |
| Diabetes | 442 | Regression | Ridge | R² = 0.461 | R² = 0.456 |
| California Housing | 200 | Regression | Ridge | R² = 0.677 | R² = 0.577 |

**Held-out score** is measured once on 20% of the rows that the agent never sees. **CV score** is the 5-fold score on the other 80%, used to choose the model. On small datasets the held-out set is only a few dozen rows or fewer (10 for Titanic), so treat those numbers as rough.

Run with `python benchmark/run_all.py`.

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

Comma-separate multiple keys per provider. Rate-limited keys go on cooldown and the pool rotates to the next one.

---

## Project structure

```
Refinery-AutoML/
├── agent/
│   ├── orchestrator.py   # agent loop (Groq + Gemini)
│   ├── key_pool.py       # multi-key rotation, per-key cooldowns
│   ├── prompts.py        # system prompt, compaction prompt
│   └── compactor.py      # history compression
├── ml/
│   └── trainer.py        # sklearn Pipeline, 5-fold CV
├── storage/
│   └── database.py       # SQLite schema and queries
├── ui/
│   └── app.py            # Streamlit dashboard
├── tests/                # pytest suite (21 tests)
├── benchmark/
│   ├── datasets/
│   └── run_all.py
├── config.py
├── main.py               # CLI entry point
└── requirements.txt
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

21 tests covering key rotation, training/preprocessing, database CRUD, and run isolation. CI runs them on every push.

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
