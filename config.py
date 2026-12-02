"""Cấu hình trung tâm cho bước chuẩn bị & hậu kiểm dữ liệu (step1..step3)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env", override=True)

DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
REVIEW = ROOT / "review"
for _p in (DATA, RESULTS, LOGS, REVIEW):
    _p.mkdir(exist_ok=True)


def env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


SEED = 42

# --- OpenRouter & 9Router API ---
OPENROUTER_BASE = env("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
OPENROUTER_KEY = env("OPENROUTER_API_KEY")
ROUTER9_BASE = env("ROUTER9_BASE", "http://localhost:20128/v1")
ROUTER9_API_KEY = env("ROUTER9_API_KEY")
HF_TOKEN = env("HF_TOKEN")

# --- Dịch & Hậu kiểm bản dịch (step2, step3) ---
TRANSLATE_VIA = env("TRANSLATE_VIA", "9router")
TRANSLATE_BASE, TRANSLATE_KEY = (
    (ROUTER9_BASE, ROUTER9_API_KEY) if TRANSLATE_VIA == "9router" else (OPENROUTER_BASE, OPENROUTER_KEY)
)
TRANSLATE_MODEL = env("TRANSLATE_MODEL", "google/gemini-2.5-flash")

BACKTRANS_VIA = "openrouter"
BACKTRANS_BASE, BACKTRANS_KEY = OPENROUTER_BASE, OPENROUTER_KEY
BACKTRANS_MODEL = env("BACKTRANS_MODEL", "google/gemini-2.5-flash")

EMB_MODEL = env("EMB_MODEL", "sentence-transformers/LaBSE")
EMB_THRESHOLD = float(env("EMB_THRESHOLD", "0.82"))
