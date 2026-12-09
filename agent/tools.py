import json
from ml.trainer import train_model, get_dataset_summary, load_and_preprocess
from storage.database import save_model, get_run_models, update_best_model, log_step

# Tool definitions for Gemini function calling

TOOLS = [
    {
        "name": "get_dataset_summary",
        "description": "Returns stats about the dataset: rows, columns, feature names, target distribution, missing values. Call this first.",
        "parameters": {
            "type": "object",
            "properties": {
                "dataset_path": {"type": "string", "description": "Path to the CSV file"},
                "target_column": {"type": "string", "description": "Name of the target/label column"}
            },
            "required": ["dataset_path", "target_column"]
        }
    },
    {
        "name": "train_model",
        "description": "Train a single ML model on the dataset with given hyperparameters. Returns CV score and artifact path.",
        "parameters": {
            "type": "object",
            "properties": {
                "model_name": {"type": "string", "description": "Name of the model, e.g. XGBoost, RandomForest"},
                "model_params": {"type": "object", "description": "Hyperparameters as key-value pairs"},
                "task_type": {"type": "string", "enum": ["classification", "regression"]}
            },
            "required": ["model_name", "model_params", "task_type"]
        }
    },
    {
        "name": "compare_models",
        "description": "Returns a ranked table of all trained models for this run with their CV scores.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "log_step",
        "description": "Log a summary of what just happened — what you decided, why, and what's next.",
        "parameters": {
            "type": "object",
            "properties": {
                "step": {"type": "string", "description": "Short step name, e.g. 'model_selection', 'tuning'"},
                "summary": {"type": "string", "description": "Plain English summary of what happened"}
            },
            "required": ["step", "summary"]
        }
    }
]


def execute_tool(tool_name: str, args: dict, run_id: str, dataset_path: str, target_column: str):
    if tool_name == "get_dataset_summary":
        return get_dataset_summary(dataset_path, target_column)

    elif tool_name == "train_model":
        X, y = load_and_preprocess(dataset_path, target_column)
        artifact_path, metrics = train_model(
            run_id,
            args["model_name"],
            args.get("model_params", {}),
            X, y,
            args["task_type"]
        )
        if artifact_path:
            save_model(run_id, args["model_name"], args.get("model_params", {}), metrics, artifact_path, "")
        return {"model_name": args["model_name"], "metrics": metrics, "artifact_path": artifact_path}

    elif tool_name == "compare_models":
        models = get_run_models(run_id)
        ranked = sorted(models, key=lambda m: json.loads(m["metrics"]).get("cv_mean", 0), reverse=True)
        return [{"model": m["model_name"], "cv_mean": json.loads(m["metrics"]).get("cv_mean"), "artifact": m["artifact_path"]} for m in ranked]

    elif tool_name == "log_step":
        log_step(run_id, args["step"], args["summary"])
        return {"logged": True}

    return {"error": f"Unknown tool: {tool_name}"}
