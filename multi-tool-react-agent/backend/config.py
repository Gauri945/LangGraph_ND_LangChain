"""Paths, environment variables, and user-facing errors."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
LLM_TEMPERATURE = 0
RECURSION_LIMIT = 15

_langsmith_key = os.getenv("LANGSMITH_API_KEY", "").strip()
if _langsmith_key and not _langsmith_key.startswith("your_"):
    # Older LangChain tracing hooks still read LANGCHAIN_API_KEY.
    os.environ.setdefault("LANGCHAIN_API_KEY", _langsmith_key)
else:
    # A placeholder key would make tracing fail before the agent can answer.
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

os.environ.setdefault("LANGCHAIN_PROJECT", "multi-tool-react-agent")


class AgentRunError(Exception):
    """An error message that is safe to show in the Streamlit UI."""


def env_value(name: str) -> str:
    return os.getenv(name, "").strip()


def is_placeholder(value: str) -> bool:
    return not value or value.startswith("your_")


def missing_env(names: list[str]) -> list[str]:
    return [name for name in names if is_placeholder(env_value(name))]


def require_env(name: str) -> str:
    value = env_value(name)
    if is_placeholder(value):
        raise AgentRunError(
            f"{name} is missing. Copy .env.example to .env and paste your key."
        )
    return value


def redact(text: str) -> str:
    cleaned = text
    for name in ("OPENAI_API_KEY", "LANGSMITH_API_KEY", "TAVILY_API_KEY"):
        secret = env_value(name)
        if secret:
            cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned


def friendly_error(exc: Exception) -> str:
    """Turn provider exceptions into a short message for the chat UI."""
    if isinstance(exc, AgentRunError):
        return str(exc)

    text = redact(str(exc)).strip()
    lowered = text.lower()
    name = type(exc).__name__.lower()

    if (
        "invalid_api_key" in lowered
        or "incorrect api key" in lowered
        or "authentication" in name
        or "401" in lowered
        or "403" in lowered
        or "api key" in lowered and "missing" not in lowered
    ):
        return (
            "An API key was rejected. Check OPENAI_API_KEY, LANGSMITH_API_KEY, "
            "and TAVILY_API_KEY in your .env file."
        )
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
        return "The API quota or rate limit was reached. Wait a moment and try again."
    if "not found" in lowered and "model" in lowered:
        return (
            f"The model '{MODEL_NAME}' is not available for this API key. "
            "Set OPENAI_MODEL to a model your account can use."
        )
    if not text:
        return "Something went wrong while running the agent. Please try again."
    if len(text) > 400:
        text = text[:400] + "..."
    return text
