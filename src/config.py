"""All the knobs in one place.

How settings are chosen, highest priority first:
  1. Environment variables, or a .env file in the data folder (written by the app's Settings panel)
  2. Auto-detection: find LM Studio (or Ollama) on localhost, read this machine's specs,
     and pick a chat model and (if there is one) an embedding model.

Any OpenAI-compatible API works (LM Studio, Ollama, vLLM, OpenAI, OpenRouter...).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = getattr(sys, "frozen", False)  # True inside the portable app (PyInstaller build)
# Read-only bundled files (data/kb, data/tickets, src/ui.html): the project folder, or the unpacked bundle.
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", ROOT))
# Where settings (.env), the embedding cache and results go: the project folder, or ~/TicketTriage.
DATA_DIR = Path(os.getenv("TTA_DATA_DIR") or (Path.home() / "TicketTriage" if FROZEN else ROOT))

for _stream in (sys.stdout, sys.stderr):  # never crash on an emoji in a Windows console
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

ENV_PATH = DATA_DIR / ".env"


def _load_dotenv(path=ENV_PATH):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.split(" #", 1)[0].strip().strip('"').strip("'"))


_load_dotenv()

KB_DIR = RESOURCE_DIR / "data" / "kb"
SAMPLE_TICKETS = RESOURCE_DIR / "data" / "tickets" / "sample_tickets.jsonl"
INDEX_PATH = DATA_DIR / "data" / "index.json"
RESULTS_DIR = DATA_DIR / "results"
TOP_K = 3

API_KEY = os.getenv("LLM_API_KEY", "lm-studio")


def _auto():
    import discover
    url, chat_models, embed_models = discover.find_server(os.getenv("LLM_BASE_URL"))
    pick = discover.recommend(chat_models, embed_models, discover.device_report()) if chat_models else {}
    return {"base_url": url, **pick}


_auto_cfg = _auto() if not (os.getenv("CHAT_MODEL") and os.getenv("LLM_BASE_URL")) else {}

BASE_URL = os.getenv("LLM_BASE_URL") or _auto_cfg.get("base_url") or "http://localhost:1234/v1"
CHAT_MODEL = os.getenv("CHAT_MODEL") or _auto_cfg.get("chat") or ""
# Optional. Empty = keyword search only (works with no embedding model at all).
EMBED_MODEL = os.getenv("EMBED_MODEL", _auto_cfg.get("embed") or "")
TIMEOUT = int(os.getenv("LLM_TIMEOUT") or _auto_cfg.get("timeout") or 600)

# Escalation thresholds. Tuned on the sample tickets: see TUNING.md.
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.7"))        # classifier self-rating
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.6"))  # cosine similarity (embeddings)
MIN_KEYWORD_SCORE = float(os.getenv("MIN_KEYWORD_SCORE", "0.4"))   # keyword match strength (no embeddings)

# fraud: never AI-only. feature requests: no article can answer them, and product should see them.
ALWAYS_ESCALATE_CATEGORIES = {"fraud_security", "feature_request"}
# Safety net that doesn't depend on the model: any of these phrases sends the ticket to a human.
RISK_KEYWORDS = ["stolen", "hacked", "unauthorized", "didn't make", "did not make", "chargeback",
                 "lawyer", "legal", "police", "identity", "lost my phone", "charged twice",
                 "double charged", "manager", "bbb",
                 # data loss
                 "all my notebooks", "everything is gone", "notes are gone", "notes disappeared"]

CATEGORIES = ["billing", "technical", "account_access", "fraud_security", "feature_request", "other"]
URGENCIES = {  # urgency -> first-response SLA
    "P1": "1 hour",           # security incident, data loss, outage affecting many users
    "P2": "4 hours",          # customer fully blocked (can't log in, payment failing)
    "P3": "1 business day",   # normal how-to or partial problem
    "P4": "3 business days",  # feature request, feedback, general question
}
SUPPORTED_LANGUAGES = {"en"}  # tickets in other languages go to a human who speaks them


def save(values):
    """Persist settings to the .env file and apply them to this running process."""
    current = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                current[k.strip()] = v.strip()
    current.update({k: str(v) for k, v in values.items()})
    ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENV_PATH.write_text("# Saved by the Ticket Triage app. Edit freely.\n"
                        + "".join(f"{k}={v}\n" for k, v in current.items()), encoding="utf-8")
    g = globals()
    mapping = {"LLM_BASE_URL": ("BASE_URL", str), "CHAT_MODEL": ("CHAT_MODEL", str),
               "EMBED_MODEL": ("EMBED_MODEL", str), "LLM_TIMEOUT": ("TIMEOUT", int),
               "MIN_CONFIDENCE": ("MIN_CONFIDENCE", float),
               "MIN_RETRIEVAL_SCORE": ("MIN_RETRIEVAL_SCORE", float),
               "MIN_KEYWORD_SCORE": ("MIN_KEYWORD_SCORE", float)}
    for k, v in values.items():
        if k in mapping:
            name, cast = mapping[k]
            g[name] = cast(v)

# nomic-embed-text (bundled with LM Studio) expects these prefixes; other models ignore them harmlessly.
EMBED_DOC_PREFIX = os.getenv("EMBED_DOC_PREFIX", "search_document: ")
EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "search_query: ")
