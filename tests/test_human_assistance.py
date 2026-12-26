"""Tests for HumanAssistance module (mocked LLMs, no API key required)."""

from __future__ import annotations

import pytest
from common import StateValidationError
from conftest import FailingLLM, FakeLLM


def test_extract_human_response_data_valid_and_invalid(human_mod):
    assert human_mod.extract_human_response_data({"data": "  Use LangGraph  "}) == "Use LangGraph"
    assert human_mod.extract_human_response_data("  Approved  ") == "Approved"

    for bad in ({}, {"data": ""}, {"data": "   "}, {"data": 123}, "", "   ", None, 42):
        with pytest.raises(StateValidationError):
            human_mod.extract_human_response_data(bad)


def test_bind_tools_safely_prefers_disabling_parallel_calls(human_mod):
    llm = FakeLLM()
    bound = human_mod.bind_tools_safely(llm, tools=["t1"])
    assert bound is llm
    assert llm.bind_tools_kwargs == [{"tools": ["t1"], "parallel_tool_calls": False}]

    class LegacyLLM:
        def __init__(self):
            self.called_with = None

        def bind_tools(self, tools):
            self.called_with = tools
            return self

    legacy = LegacyLLM()
    assert human_mod.bind_tools_safely(legacy, tools=["t1"]) is legacy
    assert legacy.called_with == ["t1"]


def test_human_chatbot_node_validation_and_error(human_mod):
    node = human_mod.make_chatbot_node(FakeLLM(["need human input"]))
    res = node({"messages": ["help me"]})
    assert res["messages"][0].content == "need human input"

    with pytest.raises(StateValidationError):
        node({"messages": []})

    failing = human_mod.make_chatbot_node(FailingLLM())
    with pytest.raises(RuntimeError, match="Chatbot invocation failed"):
        failing({"messages": ["help"]})


def test_run_with_thread_streams_and_validates(human_mod):
    captured = {}

    class DummyGraph:
        def stream(self, payload, config, stream_mode="values"):
            captured["payload"] = payload
            captured["config"] = config
            captured["stream_mode"] = stream_mode
            yield {"messages": ["done"]}

    events = human_mod.run_with_thread(DummyGraph(), "Need help", thread_id="hil-1")
    assert events == [{"messages": ["done"]}]
    assert captured["config"] == {"configurable": {"thread_id": "hil-1"}}
    assert captured["stream_mode"] == "values"

    with pytest.raises(StateValidationError):
        human_mod.run_with_thread(DummyGraph(), "   ", thread_id="hil-1")


def test_human_assistance_graph_compile_and_interrupt(human_mod):
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import MemorySaver

    class InterruptOnceLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "call_1", "name": "human_assistance", "args": {"query": "Need advice"}}],
                )
            return AIMessage(content="Thanks for the expert advice!")

    graph = human_mod.build_human_assistance_graph(
        llm=InterruptOnceLLM(),
        tools=[human_mod.create_human_assistance_tool()],
        checkpointer=MemorySaver(),
    )
    events = human_mod.run_with_thread(graph, "Help me build an agent", thread_id="hil-test")
    assert len(events) >= 1

    resumed = human_mod.resume_with_human_response(
        graph,
        "Use LangGraph with MemorySaver.",
        thread_id="hil-test",
    )
    assert resumed[-1]["messages"][-1].content == "Thanks for the expert advice!"
