"""Tests for MultiAgents module (mocked LLMs, no API key required)."""

from __future__ import annotations

import pytest
from common import StateValidationError
from conftest import FailingLLM, FakeLLM, FakeMessage


def test_validate_supervisor_state_defaults_and_errors(multi_mod):
    validated = multi_mod.validate_supervisor_state({"messages": []})
    assert validated["next_agent"] == ""
    assert validated["task_complete"] is False
    assert validated["iteration_count"] == 0
    assert validated["max_iterations"] == multi_mod.DEFAULT_MAX_ITERATIONS

    for bad_state in (
        "not-a-dict",
        {"messages": "should-be-list"},
        {"messages": [], "research_data": 123},
        {"messages": [], "task_complete": "yes"},
        {"messages": [], "iteration_count": -1},
        {"messages": [], "iteration_count": True},
        {"messages": [], "max_iterations": 0},
    ):
        with pytest.raises(StateValidationError):
            multi_mod.validate_supervisor_state(bad_state)


def test_extract_initial_task_prevents_overwrite_regression(multi_mod):
    state = {
        "messages": [
            FakeMessage("Benefits and risks of AI in healthcare?", msg_type="human"),
            FakeMessage("Researcher: completed research", msg_type="ai"),
            FakeMessage("Analyst: completed analysis", msg_type="ai"),
        ]
    }
    assert multi_mod.extract_initial_task(state) == "Benefits and risks of AI in healthcare?"

    state_with_explicit = {
        "current_task": "Explicit original task",
        "messages": [FakeMessage("Analyst output", msg_type="ai")],
    }
    assert multi_mod.extract_initial_task(state_with_explicit) == "Explicit original task"


def test_parse_supervisor_decision_guardrails(multi_mod):
    # Premature DONE without completed steps should fall back to researcher
    assert (
        multi_mod.parse_supervisor_decision(
            "DONE", has_research=False, has_analysis=False, has_report=False
        )
        == "researcher"
    )
    # Prevent re-running completed researcher
    assert (
        multi_mod.parse_supervisor_decision(
            "researcher", has_research=True, has_analysis=False, has_report=False
        )
        == "analyst"
    )
    assert (
        multi_mod.parse_supervisor_decision(
            "writer", has_research=True, has_analysis=True, has_report=False
        )
        == "writer"
    )
    assert (
        multi_mod.parse_supervisor_decision(
            "anything", has_research=True, has_analysis=True, has_report=True
        )
        == "end"
    )


def test_router_valid_completion_loop_guard_and_fallback(multi_mod):
    assert multi_mod.router({"messages": [], "next_agent": "researcher"}) == "researcher"
    assert multi_mod.router({"messages": [], "next_agent": "end"}) == "__end__"
    assert multi_mod.router({"messages": [], "next_agent": "analyst", "task_complete": True}) == "__end__"
    assert (
        multi_mod.router(
            {"messages": [], "next_agent": "researcher", "iteration_count": 5, "max_iterations": 5}
        )
        == "__end__"
    )
    assert multi_mod.router({"messages": [], "next_agent": "unknown_agent"}) == "supervisor"


def test_full_supervisor_node_pipeline_preserves_topic(multi_mod):
    original_topic = "Benefits and risks of AI in healthcare"
    llm = FakeLLM(
        [
            "researcher",
            "Key facts: AI improves diagnostics and triage.",
            "analyst",
            "Insights: High diagnostic accuracy, privacy risks remain.",
            "writer",
            "Executive Summary: Adopt AI with governance.",
            "DONE",
        ]
    )

    supervisor = multi_mod.make_supervisor_agent(llm)
    researcher = multi_mod.make_researcher_agent(llm)
    analyst = multi_mod.make_analyst_agent(llm)
    writer = multi_mod.make_writer_agent(llm)

    state = {
        "messages": [FakeMessage(original_topic, msg_type="human")],
        "next_agent": "supervisor",
        "research_data": "",
        "analysis": "",
        "final_report": "",
        "task_complete": False,
        "current_task": original_topic,
        "iteration_count": 0,
        "max_iterations": 10,
    }

    visited = []
    while True:
        target = multi_mod.router(state)
        if target == "__end__":
            break
        visited.append(target)
        node_fn = {
            "supervisor": supervisor,
            "researcher": researcher,
            "analyst": analyst,
            "writer": writer,
        }[target]
        update = node_fn(state)
        merged_messages = state["messages"] + update.get("messages", [])
        state = {**state, **update, "messages": merged_messages}

    assert visited == ["supervisor", "researcher", "supervisor", "analyst", "supervisor", "writer"]
    assert state["task_complete"] is True
    assert state["current_task"] == original_topic
    assert f"Topic: {original_topic}" in state["final_report"]


def test_supervisor_fallback_and_agent_error_handling(multi_mod):
    supervisor = multi_mod.make_supervisor_agent(FailingLLM())
    out = supervisor({"messages": [FakeMessage("Test task", msg_type="human")]})
    assert out["next_agent"] == "researcher"
    assert out["current_task"] == "Test task"

    # Iteration cap stops runaway loop
    capped = multi_mod.make_supervisor_agent(FakeLLM(["researcher"]), default_max_iterations=1)
    cap_out = capped({"messages": [FakeMessage("Loop", msg_type="human")], "iteration_count": 1})
    assert cap_out["next_agent"] == "end"
    assert cap_out["task_complete"] is True

    # Worker preconditions & failure wrapping
    with pytest.raises(StateValidationError):
        multi_mod.make_analyst_agent(FakeLLM())({"messages": [], "research_data": ""})
    with pytest.raises(StateValidationError):
        multi_mod.make_writer_agent(FakeLLM())({"messages": [], "research_data": "", "analysis": ""})
    with pytest.raises(RuntimeError, match="Researcher agent failed"):
        multi_mod.make_researcher_agent(FailingLLM())({"messages": [FakeMessage("x", msg_type="human")]})
    with pytest.raises(RuntimeError, match="empty content"):
        multi_mod.make_researcher_agent(FakeLLM(["   "]))({"messages": [FakeMessage("x", msg_type="human")]})


def test_invoke_supervisor_workflow_passes_thread_config(multi_mod):
    captured = {}

    class DummyGraph:
        def invoke(self, state, config=None):
            captured["state"] = state
            captured["config"] = config
            return {"final_report": "ok"}

    res = multi_mod.invoke_supervisor_workflow(DummyGraph(), "AI safety", thread_id="multi-99")
    assert res == {"final_report": "ok"}
    assert captured["config"] == {"configurable": {"thread_id": "multi-99"}}
    assert captured["state"]["current_task"] == "AI safety"
    assert captured["state"]["iteration_count"] == 0


def test_multi_agent_langgraph_compilation_and_checkpointing(multi_mod):
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage

    class MockChatModel:
        def __init__(self):
            self.replies = [
                "researcher",
                "Mock research data",
                "analyst",
                "Mock analysis data",
                "writer",
                "Mock final report body",
            ]

        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, messages):
            text = self.replies.pop(0) if self.replies else "DONE"
            return AIMessage(content=text)

    graph = multi_mod.build_supervisor_workflow(llm=MockChatModel(), use_memory=True)
    assert graph.checkpointer is not None
    result = multi_mod.invoke_supervisor_workflow(graph, "AI in education", thread_id="sup-1")
    assert result["task_complete"] is True
    assert "Topic: AI in education" in result["final_report"]

    seq_graph = multi_mod.build_sequential_workflow(llm=MockChatModel(), tools=[], use_memory=True)
    assert seq_graph.checkpointer is not None
