"""Shared utilities for LangGraph-Ai-Agent modules.

Provides centralized:
- Structured logging configuration
- Environment variable loading and validation (without leaking secrets)
- Groq LLM initialization (``groq:llama-3.3-70b-versatile`` by default)
- Thread ID configuration helpers
- Checkpointer creation (``MemorySaver`` default, optional SQLite backend)
- Basic message input validation
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional, Sequence

DEFAULT_GROQ_MODEL = "groq:llama-3.3-70b-versatile"
DEFAULT_THREAD_ID = "default"
ENV_GROQ_API_KEY = "GROQ_API_KEY"
ENV_TAVILY_API_KEY = "TAVILY_API_KEY"


class ConfigurationError(ValueError):
    """Raised when required configuration or environment variables are missing or invalid."""


class StateValidationError(ValueError):
    """Raised when graph input or agent state fails validation."""


class StructuredFormatter(logging.Formatter):
    """Compact structured key=value log formatter safe for secrets."""

    def format(self, record: logging.LogRecord) -> str:
        base = (
            f"ts={self.formatTime(record, '%Y-%m-%dT%H:%M:%S')} "
            f"level={record.levelname} "
            f"logger={record.name} "
            f"msg={record.getMessage()!r}"
        )
        extras = getattr(record, "structured", None)
        if isinstance(extras, Mapping) and extras:
            pairs = " ".join(f"{k}={v!r}" for k, v in extras.items())
            base = f"{base} {pairs}"
        if record.exc_info:
            base = f"{base} exc={self.formatException(record.exc_info)!r}"
        return base


def setup_logger(name: str = "langgraph_ai_agent", level: Optional[str] = None) -> logging.Logger:
    """Return a configured logger using structured key=value formatting."""
    logger = logging.getLogger(name)
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)
        logger.propagate = False

    return logger


def load_environment(dotenv_path: Optional[str] = None) -> bool:
    """Load variables from a ``.env`` file if ``python-dotenv`` is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False

    return bool(load_dotenv(dotenv_path=dotenv_path))


def validate_env_vars(
    required: Sequence[str] = (ENV_GROQ_API_KEY,),
    optional: Sequence[str] = (ENV_TAVILY_API_KEY,),
    env: Optional[Mapping[str, str]] = None,
    logger: Optional[logging.Logger] = None,
) -> dict[str, bool]:
    """Validate presence and non-emptiness of environment variables.

    Returns a mapping of variable name -> whether it is set. Never includes
    secret values in returned data, error messages, or logs.
    """
    source = env if env is not None else os.environ
    log = logger or setup_logger(__name__)
    status: dict[str, bool] = {}
    missing: list[str] = []

    for var in required:
        value = source.get(var)
        is_set = bool(value and value.strip())
        status[var] = is_set
        if not is_set:
            missing.append(var)

    for var in optional:
        value = source.get(var)
        is_set = bool(value and value.strip())
        status[var] = is_set
        if not is_set:
            log.warning(
                "Optional environment variable is not set",
                extra={"structured": {"env_var": var, "status": "missing"}},
            )

    if missing:
        joined = ", ".join(missing)
        log.error(
            "Missing required environment variables",
            extra={"structured": {"missing": joined}},
        )
        raise ConfigurationError(
            f"Missing required environment variable(s): {joined}. "
            "Set them in your shell or .env file (see .env.example)."
        )

    return status


def require_groq_api_key(
    *,
    load_dotenv_file: bool = True,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Ensure ``GROQ_API_KEY`` is configured and non-empty without exposing it."""
    if load_dotenv_file and env is None:
        load_environment()

    source = env if env is not None else os.environ
    validate_env_vars(required=(ENV_GROQ_API_KEY,), optional=(), env=source)
    return source[ENV_GROQ_API_KEY].strip()


def get_tavily_api_key(
    *,
    required: bool = False,
    load_dotenv_file: bool = True,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Fetch ``TAVILY_API_KEY`` optionally enforcing presence."""
    if load_dotenv_file and env is None:
        load_environment()

    source = env if env is not None else os.environ
    if required:
        validate_env_vars(required=(ENV_TAVILY_API_KEY,), optional=(), env=source)
        return source[ENV_TAVILY_API_KEY].strip()

    value = source.get(ENV_TAVILY_API_KEY)
    return value.strip() if value and value.strip() else None


def init_groq_llm(
    model: str = DEFAULT_GROQ_MODEL,
    *,
    init_chat_model_fn: Optional[Any] = None,
    validate_env: bool = True,
    **kwargs: Any,
) -> Any:
    """Initialize the Groq chat model via LangChain's ``init_chat_model``.

    Preserves Groq as the provider and validates ``GROQ_API_KEY`` before
    initialization unless ``validate_env=False`` (useful for mocked tests).
    """
    log = setup_logger(__name__)
    if not isinstance(model, str) or not model.strip():
        raise ConfigurationError("Model name must be a non-empty string.")
    if not model.startswith("groq:"):
        raise ConfigurationError(
            f"Unsupported model provider in {model!r}. Expected a 'groq:' model identifier."
        )

    if validate_env:
        require_groq_api_key(load_dotenv_file=True)

    if init_chat_model_fn is None:
        try:
            from langchain.chat_models import init_chat_model as _init_chat_model
        except ImportError as exc:
            raise ConfigurationError(
                "langchain is not installed. Install dependencies from requirements.txt."
            ) from exc
        init_chat_model_fn = _init_chat_model

    try:
        llm = init_chat_model_fn(model, **kwargs)
    except Exception as exc:
        log.error(
            "Failed to initialize Groq LLM",
            extra={"structured": {"model": model, "error_type": type(exc).__name__}},
        )
        raise RuntimeError(f"Failed to initialize Groq model '{model}': {exc}") from exc

    log.info("Initialized Groq LLM", extra={"structured": {"model": model}})
    return llm


def build_thread_config(thread_id: str = DEFAULT_THREAD_ID, **extra_configurable: Any) -> dict[str, dict[str, Any]]:
    """Build and validate a LangGraph ``configurable`` dict with a ``thread_id``."""
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise StateValidationError("thread_id must be a non-empty string.")

    configurable: dict[str, Any] = {"thread_id": thread_id.strip()}
    configurable.update(extra_configurable)
    return {"configurable": configurable}


def validate_messages_input(messages: Any) -> list[Any]:
    """Validate that a graph ``messages`` input is a non-empty string or list."""
    if isinstance(messages, str):
        if not messages.strip():
            raise StateValidationError("Message string must not be empty or whitespace.")
        return [messages]

    if isinstance(messages, list):
        if not messages:
            raise StateValidationError("Messages list must not be empty.")
        return messages

    raise StateValidationError(
        f"Messages must be a non-empty str or list, got {type(messages).__name__}."
    )


def get_checkpointer(backend: str = "memory", db_path: str = "checkpoints.sqlite") -> Any:
    """Create a LangGraph checkpointer.

    Args:
        backend: ``"memory"`` (default, in-memory ``MemorySaver``) or
            ``"sqlite"`` (optional persistent ``SqliteSaver`` if
            ``langgraph-checkpoint-sqlite`` is installed).
        db_path: SQLite database file path used when ``backend="sqlite"``.
    """
    normalized = backend.strip().lower() if isinstance(backend, str) else ""
    if normalized == "memory":
        try:
            from langgraph.checkpoint.memory import MemorySaver
        except ImportError as exc:
            raise ConfigurationError(
                "langgraph is not installed. Install dependencies from requirements.txt."
            ) from exc
        return MemorySaver()

    if normalized == "sqlite":
        raise ConfigurationError(
            "SQLite checkpointer is a context-managed resource. "
            "Use `sqlite_checkpointer(db_path)` context manager instead."
        )

    raise ConfigurationError(
        f"Unknown checkpointer backend {backend!r}. Expected 'memory' or 'sqlite'."
    )


@contextmanager
def sqlite_checkpointer(db_path: str = "checkpoints.sqlite") -> Iterator[Any]:
    """Optional persistent SQLite checkpointer context manager.

    Requires the optional package ``langgraph-checkpoint-sqlite``.
    """
    if not isinstance(db_path, str) or not db_path.strip():
        raise ConfigurationError("db_path must be a non-empty string.")
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise ConfigurationError(
            "Optional persistent checkpointing requires 'langgraph-checkpoint-sqlite'. "
            "Install it with: pip install langgraph-checkpoint-sqlite"
        ) from exc

    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        yield checkpointer


def extract_message_content(message: Any) -> str:
    """Safely extract text content from a LangChain message, dict, or string."""
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    if isinstance(message, Mapping):
        content = message.get("content", "")
        return str(content) if content is not None else ""
    content = getattr(message, "content", None)
    if content is None:
        return str(message)
    return str(content)
