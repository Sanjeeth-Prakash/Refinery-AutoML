import json
import re
from contextvars import ContextVar
import time
import uuid
from agent.prompts import SYSTEM_PROMPT, COMPACTION_PROMPT
from agent.compactor import should_compact
from storage.database import init_db, save_run, update_best_model, update_task_type, set_holdout_score, get_run_models, save_model, log_step as db_log_step
from ml.trainer import train_model, get_dataset_summary, load_and_preprocess, split_holdout, finalize_model
from agent.key_pool import KeyPool
from config import GEMINI_API_KEYS, GEMINI_MODEL, GROQ_API_KEYS, GROQ_MODEL, LLM_PROVIDER

# ── Shared run context ─────────────────────────────────────────────────────
# Per-thread, so simultaneous runs never see each other's data.
_run_context: ContextVar[dict] = ContextVar("run_context")


# ── Tool functions (called by the LLM) ────────────────────────────────────

def tool_get_dataset_summary() -> dict:
    """Get statistics about the current dataset."""
    # Takes no path on purpose: the model must not choose which file is read.
    ctx = _run_context.get()
    return get_dataset_summary(ctx["dataset_path"], ctx["target_column"])


def tool_train_model(model_name: str, task_type: str, model_params: str = "{}") -> dict:
    ctx = _run_context.get()
    if isinstance(model_params, str):
        # LLMs sometimes write Python literals (None/True/False) instead of
        # JSON (null/true/false) inside the params string — normalize before parsing.
        cleaned = re.sub(r'\bNone\b', 'null', model_params)
        cleaned = re.sub(r'\bTrue\b', 'true', cleaned)
        cleaned = re.sub(r'\bFalse\b', 'false', cleaned)
        try:
            params = json.loads(cleaned)
        except json.JSONDecodeError:
            params = {}
    else:
        params = model_params or {}
    X, y = load_and_preprocess(ctx["dataset_path"], ctx["target_column"])
    X_train, _, y_train, _ = split_holdout(X, y, task_type)
    artifact_path, metrics = train_model(ctx["run_id"], model_name, params, X_train, y_train, task_type)
    if artifact_path:
        update_task_type(ctx["run_id"], task_type)
        save_model(ctx["run_id"], model_name, params, metrics, artifact_path, "")
        return {"model_name": model_name, "metrics": metrics, "artifact_path": artifact_path}
    if metrics.get("error"):
        return {"error": f"{model_name} failed: {metrics['error']}"}
    supported = "LogisticRegression, RandomForest, GradientBoosting, XGBoost, KNN, SVM" if task_type == "classification" \
        else "Ridge, RandomForest, GradientBoosting, XGBoost, SVM"
    return {"error": f"'{model_name}' is not supported for {task_type}. Supported models: {supported}"}


def tool_compare_models() -> list:
    models = get_run_models(_run_context.get()["run_id"])
    ranked = sorted(models, key=lambda m: json.loads(m["metrics"]).get("cv_mean", 0), reverse=True)
    return [
        {"model": m["model_name"], "cv_mean": json.loads(m["metrics"]).get("cv_mean"), "artifact": m["artifact_path"]}
        for m in ranked
    ]


def tool_log_step(step: str, summary: str) -> dict:
    db_log_step(_run_context.get()["run_id"], step, summary)
    return {"logged": True}


TOOL_MAP = {
    "tool_get_dataset_summary": tool_get_dataset_summary,
    "tool_train_model": tool_train_model,
    "tool_compare_models": tool_compare_models,
    "tool_log_step": tool_log_step,
}

# OpenAI-compatible tool schemas (used by Groq)
GROQ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "tool_get_dataset_summary",
            "description": "Get statistics about the dataset: rows, columns, feature names, missing values, target info.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_train_model",
            "description": "Train a single ML model and return its cross-validation score.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_name": {"type": "string", "description": "e.g. XGBoost, RandomForest, LogisticRegression"},
                    "task_type": {"type": "string", "enum": ["classification", "regression"]},
                    "model_params": {"type": "string", "description": "JSON string of hyperparameters, e.g. '{\"n_estimators\": 100}'"},
                },
                "required": ["model_name", "task_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_compare_models",
            "description": "Return a ranked list of all models trained so far in this run, best first.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_log_step",
            "description": "Log what just happened — what you decided and why. Call after each major action.",
            "parameters": {
                "type": "object",
                "properties": {
                    "step": {"type": "string", "description": "Short step name"},
                    "summary": {"type": "string", "description": "What happened and why"},
                },
                "required": ["step", "summary"],
            },
        },
    },
]


# ── Provider clients ───────────────────────────────────────────────────────

def _make_groq_client(api_key: str):
    from groq import Groq
    return Groq(api_key=api_key)


def _make_gemini_client(api_key: str):
    from google import genai
    return genai.Client(api_key=api_key)


# ── Groq agent loop ────────────────────────────────────────────────────────

def _run_groq(first_message: str, log, run_id: str) -> tuple[list, int]:
    import re
    pool = KeyPool(GROQ_API_KEYS)
    log(f"[KEY POOL] {pool.status()} loaded.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": first_message},
    ]
    total_tokens = 0

    def call_groq():
        last_err = None
        for _ in range(len(GROQ_API_KEYS) * 3):  # max retries across all keys
            key = pool.get()
            client = _make_groq_client(key)
            try:
                return client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=messages,
                    tools=GROQ_TOOLS,
                    tool_choice="auto",
                )
            except Exception as e:
                err = str(e)
                if "429" in err or "rate" in err.lower():
                    retry_after = 60.0
                    m = re.search(r"retry.{0,10}(\d+)s", err, re.IGNORECASE)
                    if m:
                        retry_after = float(m.group(1))
                    pool.mark_rate_limited(key, retry_after)
                    last_err = e
                    # pool.get() will wait if all keys exhausted, then retry
                else:
                    raise
        raise RuntimeError(f"All keys exhausted after retries: {last_err}")

    for turn in range(20):
        log(f"\n--- Turn {turn + 1} ---")
        response = call_groq()

        total_tokens += response.usage.total_tokens if response.usage else 0
        msg = response.choices[0].message
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})

        if not msg.tool_calls:
            log(f"\n[AGENT DONE]\n{msg.content}")
            break

        for call in msg.tool_calls:
            fn_name = call.function.name
            fn_args = json.loads(call.function.arguments)
            log(f"[TOOL] {fn_name}({fn_args})")

            func = TOOL_MAP.get(fn_name)
            result = func(**fn_args) if func else {"error": f"Unknown tool {fn_name}"}
            log(f"[RESULT] {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })

        time.sleep(2)  # small buffer between turns

    return messages, total_tokens


# ── Gemini agent loop ──────────────────────────────────────────────────────

def _run_gemini(first_message: str, log, run_id: str) -> tuple[list, int]:
    import re
    from google import genai
    from google.genai import types

    pool = KeyPool(GEMINI_API_KEYS)
    log(f"[KEY POOL] {pool.status()} loaded.")

    history = [types.Content(role="user", parts=[types.Part(text=first_message)])]
    total_tokens = 0

    GEMINI_TOOLS = [tool_get_dataset_summary, tool_train_model, tool_compare_models, tool_log_step]

    def call_gemini(contents):
        last_err = None
        for _ in range(len(GEMINI_API_KEYS) * 3):
            key = pool.get()
            client = _make_gemini_client(key)
            try:
                return client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=GEMINI_TOOLS,
                    )
                )
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    retry_after = 60.0
                    m = re.search(r"retry.{0,10}(\d+)s", err, re.IGNORECASE)
                    if m:
                        retry_after = float(m.group(1))
                    pool.mark_rate_limited(key, retry_after)
                    last_err = e
                else:
                    raise
        raise RuntimeError(f"All Gemini keys exhausted: {last_err}")

    for turn in range(20):
        log(f"\n--- Turn {turn + 1} ---")

        if should_compact(history):
            log("[COMPACTOR] Compacting context...")
            history_text = "\n\n".join(
                f"[{c.role.upper()}]: {' | '.join(p.text for p in c.parts if hasattr(p, 'text') and p.text)}"
                for c in history
            )
            compact_resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"{COMPACTION_PROMPT}\n\n---\n{history_text}"
            )
            history = [
                types.Content(role="user", parts=[types.Part(text=f"[COMPACTED SUMMARY]\n{compact_resp.text}")]),
                types.Content(role="model", parts=[types.Part(text="Understood. Continuing from summary.")]),
            ] + history[-2:]

        response = call_gemini(history)
        total_tokens += getattr(getattr(response, "usage_metadata", None), "total_token_count", 0)
        history.append(response.candidates[0].content)

        fn_calls = [p for p in response.candidates[0].content.parts if p.function_call]
        if not fn_calls:
            log(f"\n[AGENT DONE]\n{response.text}")
            break

        tool_responses = []
        for part in fn_calls:
            fn = part.function_call
            log(f"[TOOL] {fn.name}({dict(fn.args)})")
            func = TOOL_MAP.get(fn.name)
            result = func(**dict(fn.args)) if func else {"error": f"Unknown tool {fn.name}"}
            log(f"[RESULT] {result}")
            tool_responses.append(
                types.Part(function_response=types.FunctionResponse(name=fn.name, response=result))
            )

        history.append(types.Content(role="user", parts=tool_responses))
        time.sleep(5)

    return history, total_tokens


# ── Main entry point ───────────────────────────────────────────────────────

def run_forge(dataset_path: str, target_column: str, verbose: bool = True,
              dataset_name: str | None = None, owner: str | None = None) -> dict:
    init_db()
    run_id = str(uuid.uuid4())[:8]
    save_run(run_id, dataset_name or dataset_path, "unknown", target_column, owner)
    _run_context.set({"run_id": run_id, "dataset_path": dataset_path, "target_column": target_column})

    def log(msg):
        if verbose:
            print(msg)

    first_message = (
        f"Dataset: {dataset_name or dataset_path}\n"
        f"Target column: {target_column}\n"
        f"Run ID: {run_id}\n\n"
        "Start by getting the dataset summary, then plan and train the best models. "
        "Compare them, tune the winner, and produce the final deployable model."
    )

    log(f"[PROVIDER] Using {LLM_PROVIDER.upper()}")

    if LLM_PROVIDER == "groq":
        _, total_tokens = _run_groq(first_message, log, run_id)
    else:
        _, total_tokens = _run_gemini(first_message, log, run_id)

    trained = get_run_models(run_id)
    best = max(trained, key=lambda m: json.loads(m["metrics"]).get("cv_mean", 0)) if trained else None
    if best:
        task_type = "classification" if json.loads(best["metrics"])["scoring"] == "f1_weighted" else "regression"
        holdout = finalize_model(best["artifact_path"], dataset_path, target_column, task_type)
        set_holdout_score(run_id, holdout)
        update_best_model(run_id, best["model_name"], json.loads(best["metrics"])["cv_mean"])
        log(f"[HOLDOUT] {best['model_name']} on unseen rows: {holdout}")

    log(f"\n[DONE] Run {run_id} complete. Tokens: {total_tokens}. Models: {len(trained)}")

    return {
        "run_id": run_id,
        "total_tokens": total_tokens,
        "models_trained": len(trained),
        "best_model": best["model_name"] if best else None,
        "best_score": json.loads(best["metrics"])["cv_mean"] if best else None,
        "artifact_path": best["artifact_path"] if best else None,
        "holdout_score": holdout if best else None,
    }
