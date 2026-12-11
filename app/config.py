"""
CitizenGov – Centralized Configuration
Reads from environment variables with sensible defaults for demo mode.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env file from project root
load_dotenv(PROJECT_ROOT / ".env")
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CONTRACTS_PATH = DATA_DIR / "sample_contracts.json"


def _env(name: str, default: str = "") -> str:
    """Read an environment variable, treating an empty value as unset
    (docker-compose passes `${VAR:-}` through as an empty string)."""
    return os.getenv(name) or default


# ── Provider selection ──────────────────────────────────────────────────
LLM_PROVIDER = _env("LLM_PROVIDER", "azure")  # "azure", "openai" or "openrouter"
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.1"))  # not sent to Azure (GPT-5.x accepts only the default)
LLM_TIMEOUT = float(_env("LLM_TIMEOUT", "120"))  # seconds

# ── Azure OpenAI (primary) ──────────────────────────────────────────────
AZURE_OPENAI_API_KEY = _env("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = _env("AZURE_OPENAI_ENDPOINT")  # e.g. https://<resource>.openai.azure.com
AZURE_OPENAI_DEPLOYMENT = _env("AZURE_OPENAI_DEPLOYMENT")  # your deployment name, not the model name
AZURE_OPENAI_API_VERSION = _env("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")

# ── OpenAI ──────────────────────────────────────────────────────────────
OPENAI_API_KEY = _env("OPENAI_API_KEY")
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-5.1")

# ── OpenRouter (fallback) ───────────────────────────────────────────────
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = _env("LLM_MODEL", "openai/gpt-oss-120b:free")

# ── Embeddings ───────────────────────────────────────────────────────────
# Multilingual model: the data and the questions are Greek.
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

# ── ChromaDB ─────────────────────────────────────────────────────────────
CHROMA_HOST = _env("CHROMA_HOST", "localhost")
CHROMA_PORT = int(_env("CHROMA_PORT", "8000"))
CHROMA_COLLECTION = _env("CHROMA_COLLECTION", "procurement_contracts")

# ── Watchdog rules ───────────────────────────────────────────────────────
ANOMALY_MULTIPLIER = float(_env("ANOMALY_MULTIPLIER", "3.0"))  # 300%


def resolve_provider(provider: str, azure_ready: bool, openai_ready: bool, openrouter_ready: bool) -> Optional[str]:
    """Pick the LLM provider to call: the requested one if it is configured,
    otherwise OpenRouter if it has a key, otherwise None (demo mode)."""
    if provider == "azure" and azure_ready:
        return "azure"
    if provider == "openai" and openai_ready:
        return "openai"
    if openrouter_ready:
        return "openrouter"
    return None


ACTIVE_PROVIDER = resolve_provider(
    LLM_PROVIDER,
    azure_ready=bool(AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT),
    openai_ready=bool(OPENAI_API_KEY),
    openrouter_ready=bool(OPENROUTER_API_KEY),
)

# ── Demo mode flag ───────────────────────────────────────────────────────
DEMO_MODE = ACTIVE_PROVIDER is None
