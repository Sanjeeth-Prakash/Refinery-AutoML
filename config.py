import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file so GEMINI_API_KEY is available (local / CLI usage)
load_dotenv()


def _get_env(key: str, default: str = "") -> str:
    """Read a setting from os.environ (local/.env) or st.secrets
    (Streamlit Cloud) — whichever is available. CLI usage never
    imports streamlit, so this import is guarded."""
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(key, default)
    except Exception:
        return default


BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "refinery.db"

ARTIFACTS_DIR.mkdir(exist_ok=True)

GEMINI_MODEL = _get_env("GEMINI_MODEL", "gemini-3.6-flash")

# Supports multiple keys: GEMINI_API_KEYS=key1,key2,key3
# Falls back to single GEMINI_API_KEY if that's all that's set
_gemini_raw = _get_env("GEMINI_API_KEYS", _get_env("GEMINI_API_KEY", ""))
GEMINI_API_KEYS = [k.strip() for k in _gemini_raw.split(",") if k.strip()]

GROQ_MODEL = "openai/gpt-oss-120b"

# Supports multiple keys: GROQ_API_KEYS=key1,key2,key3
# Falls back to single GROQ_API_KEY if that's all that's set
_raw = _get_env("GROQ_API_KEYS", _get_env("GROQ_API_KEY", ""))
GROQ_API_KEYS = [k.strip() for k in _raw.split(",") if k.strip()]

# Which provider to use: "gemini" or "groq"
LLM_PROVIDER = _get_env("LLM_PROVIDER", "gemini")

# How many tokens before we compress the conversation history
COMPACTION_THRESHOLD = 50_000

# ML settings
MAX_TRAINING_TIME_SECONDS = 300
CV_FOLDS = 5
MIN_ROWS_FOR_HOLDOUT = 25
