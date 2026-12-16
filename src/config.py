"""Central configuration.

Everything is read from environment variables (optionally loaded from a local
``.env`` file) *at call time*, so tests and scripts can change settings freely.
Paths are anchored to the project root, so the scripts work from any directory.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Quiet, Windows-friendly defaults (must be set before chromadb / HF are imported).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # real environment variables win; missing file is fine

SIMPLE_COLLECTION = "simple_collection"
SEMANTIC_COLLECTION = "semantic_collection"


class ConfigError(RuntimeError):
    """Raised when required configuration (API key, DB, ...) is missing."""


def env(name: str, default=None):
    """Return an environment variable, treating empty strings as 'not set'."""
    value = os.getenv(name)
    return value if value not in (None, "") else default


def raw_data_dir() -> Path:
    return Path(env("RAW_DATA_DIR", ROOT / "data" / "raw"))


def chroma_dir() -> str:
    return str(env("CHROMA_DIR", ROOT / "chroma_db"))


def results_dir() -> Path:
    return Path(env("RESULTS_DIR", ROOT / "results"))


def golden_dataset_path() -> Path:
    return Path(env("GOLDEN_DATASET", ROOT / "data" / "golden_dataset.json"))
