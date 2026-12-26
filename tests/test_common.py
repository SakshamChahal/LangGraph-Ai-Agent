"""Unit tests for shared utilities in common.py."""

from __future__ import annotations

import logging

import common
import pytest
from common import (
    DEFAULT_GROQ_MODEL,
    ConfigurationError,
    StateValidationError,
    build_thread_config,
    extract_message_content,
    get_checkpointer,
    get_tavily_api_key,
    init_groq_llm,
    require_groq_api_key,
    setup_logger,
    sqlite_checkpointer,
    validate_env_vars,
    validate_messages_input,
)


def test_validate_env_vars_success():
    env = {"GROQ_API_KEY": "gsk_test_value_123", "TAVILY_API_KEY": "tvly_test_456"}
    status = validate_env_vars(env=env)
    assert status == {"GROQ_API_KEY": True, "TAVILY_API_KEY": True}


def test_validate_env_vars_missing_required_raises_without_leaking():
    with pytest.raises(ConfigurationError) as exc_info:
        validate_env_vars(env={"GROQ_API_KEY": "   ", "TAVILY_API_KEY": "secret_tvly"})
    message = str(exc_info.value)
    assert "GROQ_API_KEY" in message
    assert "secret_tvly" not in message


def test_require_groq_api_key_strips_value():
    key = require_groq_api_key(load_dotenv_file=False, env={"GROQ_API_KEY": "  test-key  "})
    assert key == "test-key"


def test_get_tavily_api_key_optional_and_required():
    assert get_tavily_api_key(required=False, load_dotenv_file=False, env={}) is None
    with pytest.raises(ConfigurationError):
        get_tavily_api_key(required=True, load_dotenv_file=False, env={})


def test_init_groq_llm_uses_mock_and_validates_provider():
    captured = {}

    def fake_init(model: str, **kwargs):
        captured["model"] = model
        captured["kwargs"] = kwargs
        return object()

    llm = init_groq_llm(
        DEFAULT_GROQ_MODEL,
        init_chat_model_fn=fake_init,
        validate_env=False,
        temperature=0.2,
    )
    assert llm is not None
    assert captured == {"model": DEFAULT_GROQ_MODEL, "kwargs": {"temperature": 0.2}}


def test_init_groq_llm_rejects_non_groq_provider():
    with pytest.raises(ConfigurationError, match="Unsupported model provider"):
        init_groq_llm("openai:gpt-4o", validate_env=False)


def test_init_groq_llm_rejects_empty_model():
    with pytest.raises(ConfigurationError, match="non-empty string"):
        init_groq_llm("   ", validate_env=False)


def test_init_groq_llm_wraps_backend_error():
    def boom(model: str, **kwargs):
        raise ValueError("bad api config")

    with pytest.raises(RuntimeError, match="Failed to initialize Groq model"):
        init_groq_llm(DEFAULT_GROQ_MODEL, init_chat_model_fn=boom, validate_env=False)


def test_build_thread_config_valid_and_invalid():
    cfg = build_thread_config(" thread-42 ", checkpoint_ns="ns")
    assert cfg == {"configurable": {"thread_id": "thread-42", "checkpoint_ns": "ns"}}

    for bad in ("", "   ", None, 123):
        with pytest.raises(StateValidationError):
            build_thread_config(bad)  # type: ignore[arg-type]


def test_validate_messages_input():
    assert validate_messages_input("hello") == ["hello"]
    assert validate_messages_input(["hello"]) == ["hello"]

    for bad in ("", "   ", [], 42, None):
        with pytest.raises(StateValidationError):
            validate_messages_input(bad)


def test_setup_logger_formats_structured_fields(capsys):
    logger = setup_logger("test_structured_logger", level="INFO")
    logger.info("hello world", extra={"structured": {"thread_id": "t-1"}})
    captured = capsys.readouterr()
    assert "level=INFO" in captured.out
    assert "msg='hello world'" in captured.out
    assert "thread_id='t-1'" in captured.out
    assert logger.level == logging.INFO


def test_get_checkpointer_rejects_invalid_and_guides_sqlite():
    with pytest.raises(ConfigurationError, match="Unknown checkpointer backend"):
        get_checkpointer("redis")

    with pytest.raises(ConfigurationError, match="sqlite_checkpointer"):
        get_checkpointer("sqlite")


def test_sqlite_checkpointer_validates_path():
    with pytest.raises(ConfigurationError, match="db_path"):
        with sqlite_checkpointer("   "):
            pass


def test_extract_message_content():
    class Obj:
        content = "from-attr"

    assert extract_message_content(None) == ""
    assert extract_message_content("plain") == "plain"
    assert extract_message_content({"content": "from-dict"}) == "from-dict"
    assert extract_message_content(Obj()) == "from-attr"
    assert common.DEFAULT_GROQ_MODEL == "groq:llama-3.3-70b-versatile"
