"""
Run Refinery on all benchmark datasets and print a results table.
Usage: python benchmark/run_all.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.orchestrator import run_forge

DATASETS = [
    {"path": "benchmark/datasets/titanic_sample.csv",   "target": "survived",    "task": "Classification"},
    {"path": "benchmark/datasets/iris.csv",              "target": "species",     "task": "Classification"},
    {"path": "benchmark/datasets/wine.csv",              "target": "quality",     "task": "Classification"},
    {"path": "benchmark/datasets/breast_cancer.csv",     "target": "malignant",   "task": "Classification"},
    {"path": "benchmark/datasets/diabetes.csv",          "target": "progression", "task": "Regression"},
    {"path": "benchmark/datasets/california_housing.csv","target": "price",       "task": "Regression"},
]

results = []

for ds in DATASETS:
    name = Path(ds["path"]).stem.replace("_", " ").title()
    rows_count = sum(1 for _ in open(ds["path"])) - 1
    print(f"\n{'='*60}")
    print(f"Running: {name}  ({rows_count} rows)  target={ds['target']}")
    print(f"{'='*60}")
    try:
        result = run_forge(
            dataset_path=ds["path"],
            target_column=ds["target"],
            verbose=True,
        )
        results.append({
            "dataset": name,
            "rows": rows_count,
            "task": ds["task"],
            "best_model": result["best_model"],
            "score": result["holdout_score"],
            "cv_score": result["best_score"],
            "models_tried": result["models_trained"],
            "tokens": result["total_tokens"],
        })
        print(f"\n✓ {name}: {result['best_model']} — {result['best_score']:.4f}")
    except Exception as e:
        print(f"\nFAILED {name}: {type(e).__name__}: {e}")
        results.append({
            "dataset": name, "rows": rows_count, "task": ds["task"],
            "best_model": "ERROR", "score": None, "models_tried": 0, "tokens": 0,
        })

# Print final table
print("\n\n" + "="*70)
print("BENCHMARK RESULTS")
print("="*70)
print(f"{'Dataset':<25} {'Task':<16} {'Best Model':<20} {'Score':<10} {'Models'}")
print("-"*70)
for r in results:
    score = f"{r['score']:.4f}" if r["score"] else "ERROR"
    metric = "F1" if r["task"] == "Classification" else "R²"
    print(f"{r['dataset']:<25} {r['task']:<16} {r['best_model']:<20} {metric}={score:<8} {r['models_tried']}")
print("="*70)

# Save results to file for README update
import json
out = Path("benchmark/results.json")
out.write_text(json.dumps(results, indent=2))
print(f"\nResults saved to {out}")
