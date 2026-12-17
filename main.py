import argparse
from agent.orchestrator import run_forge

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ModelForge — LLM-driven AutoML Agent")
    parser.add_argument("--data", required=True, help="Path to your CSV dataset")
    parser.add_argument("--target", required=True, help="Target/label column name")
    parser.add_argument("--quiet", action="store_true", help="Suppress verbose output")
    args = parser.parse_args()

    result = run_forge(
        dataset_path=args.data,
        target_column=args.target,
        verbose=not args.quiet
    )

    print("\n========== ModelForge Results ==========")
    print(f"Run ID       : {result['run_id']}")
    print(f"Models tried : {result['models_trained']}")
    print(f"Best model   : {result['best_model']}")
    print(f"Best score   : {result['best_score']:.4f}" if result['best_score'] else "Best score   : N/A")
    print(f"Holdout score: {result['holdout_score']:.4f}" if result['holdout_score'] is not None else "Holdout score: N/A (too few rows)")
    print(f"Artifact     : {result['artifact_path']}")
    print(f"Total tokens : {result['total_tokens']}")
    print("========================================")
