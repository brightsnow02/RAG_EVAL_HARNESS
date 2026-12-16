"""LLM + embedding factories.

This is the ONLY place that knows which provider is used. To switch from the
free Gemini key to something else later, edit ``.env`` - no code changes.
"""
from functools import lru_cache
from typing import Optional

from src.config import ConfigError, env

DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
DEFAULT_LOCAL_EMBEDDING = "BAAI/bge-small-en-v1.5"

_rate_limiter = None


def llm_provider() -> str:
    return str(env("LLM_PROVIDER", "gemini")).lower()


def embedding_provider() -> str:
    return str(env("EMBEDDING_PROVIDER", "local")).lower()


def _google_key() -> Optional[str]:
    return env("GOOGLE_API_KEY") or env("GEMINI_API_KEY")


def _require(value, name: str, hint: str):
    if not value:
        raise ConfigError(
            f"{name} is not set. {hint}\n"
            "Copy .env.example to .env and put your key there (never in the code)."
        )
    return value


def _shared_rate_limiter():
    """One limiter shared by the agent and the Ragas judge (free tiers are per-project)."""
    global _rate_limiter
    rpm = float(env("LLM_RPM", "8"))
    if rpm <= 0:
        return None
    if _rate_limiter is None:
        from langchain_core.rate_limiters import InMemoryRateLimiter

        _rate_limiter = InMemoryRateLimiter(
            requests_per_second=rpm / 60.0, check_every_n_seconds=0.1, max_bucket_size=1
        )
    return _rate_limiter


# --------------------------------------------------------------------------- LLM
def get_llm(model: Optional[str] = None):
    provider = llm_provider()
    temperature = env("LLM_TEMPERATURE")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = _require(_google_key(), "GOOGLE_API_KEY", "Get a free key at https://aistudio.google.com/apikey.")
        kwargs = dict(
            model=model or env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            google_api_key=key,
            max_retries=6,
            rate_limiter=_shared_rate_limiter(),
        )
        if temperature is not None:  # Gemini 3 models prefer their default temperature
            kwargs["temperature"] = float(temperature)
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "openai":  # also Groq / OpenRouter / Ollama via OPENAI_BASE_URL
        from langchain_openai import ChatOpenAI

        key = _require(env("OPENAI_API_KEY"), "OPENAI_API_KEY", "Required when LLM_PROVIDER=openai.")
        return ChatOpenAI(
            model=model or env("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=key,
            base_url=env("OPENAI_BASE_URL"),
            temperature=float(temperature) if temperature is not None else 0.0,
            max_retries=6,
            rate_limiter=_shared_rate_limiter(),
        )

    raise ConfigError(f"Unknown LLM_PROVIDER '{provider}'. Use 'gemini' or 'openai'.")


def get_judge_llm():
    """LLM used by Ragas to score answers (defaults to the same model as the agent)."""
    return get_llm(model=env("JUDGE_MODEL"))


# ------------------------------------------------------------------- embeddings
def _embedding_model_name(provider: str) -> str:
    if provider == "local":
        return str(env("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING))
    if provider == "gemini":
        return str(env("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"))
    if provider == "openai":
        return str(env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    if provider == "fake":
        return "hashing-256"
    raise ConfigError(f"Unknown EMBEDDING_PROVIDER '{provider}'. Use local, gemini, openai or fake.")


def embedding_signature() -> str:
    """Identifies the embedding model. Stored with each Chroma collection so a
    provider switch without re-ingesting is caught with a clear message."""
    provider = embedding_provider()
    return f"{provider}:{_embedding_model_name(provider)}"


def get_embeddings():
    provider = embedding_provider()
    return _build_embeddings(provider, _embedding_model_name(provider), _google_key(), env("OPENAI_BASE_URL"))


@lru_cache(maxsize=4)
def _build_embeddings(provider: str, model: str, google_key: Optional[str], openai_base_url: Optional[str]):
    """Cached so the (large) local model is loaded once per process."""
    if provider == "local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            return HuggingFaceEmbeddings(model_name=model, encode_kwargs={"normalize_embeddings": True})
        except ImportError as exc:
            raise ConfigError(
                "Local embeddings need sentence-transformers: pip install sentence-transformers"
            ) from exc

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        _require(google_key, "GOOGLE_API_KEY", "Required when EMBEDDING_PROVIDER=gemini.")
        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=google_key)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        key = _require(env("OPENAI_API_KEY"), "OPENAI_API_KEY", "Required when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbeddings(
            model=model,
            api_key=key,
            base_url=openai_base_url,
            check_embedding_ctx_length=openai_base_url is None,
        )

    if provider == "fake":
        from src.offline import HashingEmbeddings

        return HashingEmbeddings(dim=256)

    raise ConfigError(f"Unknown EMBEDDING_PROVIDER '{provider}'.")
