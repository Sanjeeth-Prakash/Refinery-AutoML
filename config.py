import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file so GEMINI_API_KEY is available
load_dotenv()

BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "refinery.db"

ARTIFACTS_DIR.mkdir(exist_ok=True)

GEMINI_MODEL = "gemini-2.0-flash"

# Supports multiple keys: GEMINI_API_KEYS=key1,key2,key3
# Falls back to single GEMINI_API_KEY if that's all that's set
_gemini_raw = os.getenv("GEMINI_API_KEYS", os.getenv("GEMINI_API_KEY", ""))
GEMINI_API_KEYS = [k.strip() for k in _gemini_raw.split(",") if k.strip()]

GROQ_MODEL = "openai/gpt-oss-120b"

# Supports multiple keys: GROQ_API_KEYS=key1,key2,key3
# Falls back to single GROQ_API_KEY if that's all that's set
_raw = os.getenv("GROQ_API_KEYS", os.getenv("GROQ_API_KEY", ""))
GROQ_API_KEYS = [k.strip() for k in _raw.split(",") if k.strip()]

# Which provider to use: "gemini" or "groq"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

# How many tokens before we compress the conversation history
COMPACTION_THRESHOLD = 50_000

# ML settings
MAX_TRAINING_TIME_SECONDS = 300
CV_FOLDS = 5
