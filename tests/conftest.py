"""Shared pytest fixtures and mocked helpers (no real API keys required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_module_from_path(module_name: str, relative_path: str) -> Any:
    """Import a Python module from a path that may contain hyphens."""
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None, f"Cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class FakeMessage:
    """Minimal message stub mimicking LangChain BaseMessage."""

    def __init__(self, content: str, msg_type: str = "ai", tool_calls: Optional[list[Any]] = None):
        self.content = content
        self.type = msg_type
        self.tool_calls = tool_calls or []


class FakeLLM:
    """Deterministic mocked LLM returning configured responses in sequence."""

    def __init__(self, responses: Optional[List[str]] = None):
        self.responses = list(responses or ["mocked response"])
        self.calls: list[Any] = []
        self.bind_tools_kwargs: list[dict[str, Any]] = []

    def invoke(self, messages: Any) -> FakeMessage:
        self.calls.append(messages)
        if not self.responses:
            return FakeMessage("default mocked response")
        text = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return FakeMessage(text)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeLLM":
        self.bind_tools_kwargs.append({"tools": list(tools), **kwargs})
        return self


class FailingLLM:
    """Mocked LLM that always raises an exception on invoke."""

    def __init__(self, error: Optional[Exception] = None):
        self.error = error or RuntimeError("Simulated Groq API error")

    def invoke(self, messages: Any) -> Any:
        raise self.error


@pytest.fixture
def basic_mod() -> Any:
    return load_module_from_path("test_basic_chatbot_mod", "1-BasiChatBot/chatbot.py")


@pytest.fixture
def human_mod() -> Any:
    return load_module_from_path("test_human_assistance_mod", "HumanAssitance/human_assistance.py")


@pytest.fixture
def multi_mod() -> Any:
    return load_module_from_path("test_multi_agents_mod", "MultiAgents/multi_agents.py")
