"""Tests for BasicChatBot module (mocked LLMs, no API key required)."""

from __future__ import annotations

import pytest
from common import StateValidationError
from conftest import FailingLLM, FakeLLM


def test_multiply_valid_and_invalid(basic_mod):
    assert basic_mod.multiply(3, 6) == 18
    assert basic_mod.multiply(-4, 5) == -20
    assert basic_mod.multiply(0, 99) == 0

    for bad_a, bad_b in ((3.5, 2), ("3", 2), (True, 2), (2, False)):
        with pytest.raises(ValueError, match="two integer arguments"):
            basic_mod.multiply(bad_a, bad_b)


def test_chatbot_node_success_and_errors(basic_mod):
    llm = FakeLLM(["Hello from mocked Groq!"])
    node = basic_mod.make_chatbot_node(llm, node_name="chatbot")
    result = node({"messages": ["hi"]})
    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "Hello from mocked Groq!"

    with pytest.raises(StateValidationError):
        node({})
    with pytest.raises(StateValidationError):
        node({"messages": []})

    failing_node = basic_mod.make_chatbot_node(FailingLLM(), node_name="chatbot")
    with pytest.raises(RuntimeError, match="LLM invocation failed"):
        failing_node({"messages": ["hi"]})


def test_invoke_with_thread_passes_validated_config(basic_mod):
    captured = {}

    class DummyGraph:
        def invoke(self, state, config=None):
            captured["state"] = state
            captured["config"] = config
            return {"messages": ["ok"]}

    out = basic_mod.invoke_with_thread(DummyGraph(), "Hello", thread_id="thread-7")
    assert out == {"messages": ["ok"]}
    assert captured["state"] == {"messages": ["Hello"]}
    assert captured["config"] == {"configurable": {"thread_id": "thread-7"}}

    with pytest.raises(StateValidationError):
        basic_mod.invoke_with_thread(DummyGraph(), "   ", thread_id="thread-7")
    with pytest.raises(StateValidationError):
        basic_mod.invoke_with_thread(DummyGraph(), "Hello", thread_id="")


def test_basic_graph_compilation_and_memory_retention(basic_mod):
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import MemorySaver

    class EchoLLM:
        def invoke(self, messages):
            return AIMessage(content=f"seen={len(messages)}")

    memory = MemorySaver()
    graph = basic_mod.build_basic_graph(llm=EchoLLM(), checkpointer=memory)

    r1 = basic_mod.invoke_with_thread(graph, "Hi I am Alice", thread_id="t-a")
    r2 = basic_mod.invoke_with_thread(graph, "What did I say?", thread_id="t-a")
    r_other = basic_mod.invoke_with_thread(graph, "New user", thread_id="t-b")

    assert r1["messages"][-1].content == "seen=1"
    assert r2["messages"][-1].content == "seen=3"
    assert r_other["messages"][-1].content == "seen=1"
