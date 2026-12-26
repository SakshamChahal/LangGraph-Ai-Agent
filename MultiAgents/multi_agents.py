"""MultiAgents module refactored from ``MultiAgents/Agents.ipynb``.

Preserves both architectures while resolving verified audit defects:
1. Sequential handoff workflow: ``researcher -> [tools] -> writer -> END``
   (wires ``execute_tools`` / ``ToolNode`` when the researcher emits tool calls).
2. Supervisor multi-agent workflow:
   ``supervisor -> router -> researcher / analyst / writer / END``
   - Properly compiles with ``MemorySaver`` checkpointer by default (fixes line 605 gap).
   - Preserves the original user request in ``current_task`` instead of overwriting it
     with the previous agent's AIMessage.
   - Adds strict ``validate_supervisor_state()`` and ``max_iterations`` loop guard.
   - Replaces deprecated ``langchain_community.tools.tavily_search.TavilySearchResults``
     with ``langchain_tavily.TavilySearch``.
   - Adds structured logging and exception handling to every agent node.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common import (  # noqa: E402
    DEFAULT_GROQ_MODEL,
    DEFAULT_THREAD_ID,
    ConfigurationError,
    StateValidationError,
    build_thread_config,
    extract_message_content,
    get_checkpointer,
    get_tavily_api_key,
    init_groq_llm,
    setup_logger,
    validate_messages_input,
)

LOGGER = setup_logger("langgraph_ai_agent.multi_agents")

VALID_AGENTS = ("supervisor", "researcher", "analyst", "writer")
DEFAULT_MAX_ITERATIONS = 10
DEFAULT_MAX_CONTEXT_CHARS = 4000


def _make_ai_message(content: str) -> Any:
    """Return a LangChain ``AIMessage`` if available, else a dict fallback."""
    try:
        from langchain_core.messages import AIMessage

        return AIMessage(content=content)
    except ImportError:
        return {"role": "assistant", "content": content}


def _make_human_message(content: str) -> Any:
    """Return a LangChain ``HumanMessage`` if available, else a dict fallback."""
    try:
        from langchain_core.messages import HumanMessage

        return HumanMessage(content=content)
    except ImportError:
        return {"role": "user", "content": content}


def _make_system_message(content: str) -> Any:
    """Return a LangChain ``SystemMessage`` if available, else a dict fallback."""
    try:
        from langchain_core.messages import SystemMessage

        return SystemMessage(content=content)
    except ImportError:
        return {"role": "system", "content": content}


def _is_human_message(message: Any) -> bool:
    """Detect whether a message object/dict/string represents a user prompt."""
    if isinstance(message, str):
        return True
    if isinstance(message, Mapping):
        role = str(message.get("role", message.get("type", ""))).lower()
        return role in ("human", "user")
    msg_type = str(getattr(message, "type", "")).lower()
    if msg_type in ("human", "user"):
        return True
    return message.__class__.__name__.lower() == "humanmessage"


def validate_supervisor_state(state: Any) -> dict[str, Any]:
    """Validate required structure and field types of ``SupervisorState``."""
    if not isinstance(state, Mapping):
        raise StateValidationError(
            f"Supervisor state must be a mapping, got {type(state).__name__}."
        )

    messages = state.get("messages", [])
    if not isinstance(messages, list):
        raise StateValidationError("State field 'messages' must be a list.")

    for str_field in ("next_agent", "research_data", "analysis", "final_report", "current_task"):
        value = state.get(str_field, "")
        if value is not None and not isinstance(value, str):
            raise StateValidationError(
                f"State field '{str_field}' must be a string, got {type(value).__name__}."
            )

    task_complete = state.get("task_complete", False)
    if not isinstance(task_complete, bool):
        raise StateValidationError(
            f"State field 'task_complete' must be a bool, got {type(task_complete).__name__}."
        )

    iteration_count = state.get("iteration_count", 0)
    if isinstance(iteration_count, bool) or not isinstance(iteration_count, int) or iteration_count < 0:
        raise StateValidationError("State field 'iteration_count' must be a non-negative integer.")

    max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise StateValidationError("State field 'max_iterations' must be a positive integer.")

    return {
        "messages": messages,
        "next_agent": (state.get("next_agent") or "").strip().lower(),
        "research_data": state.get("research_data") or "",
        "analysis": state.get("analysis") or "",
        "final_report": state.get("final_report") or "",
        "task_complete": task_complete,
        "current_task": (state.get("current_task") or "").strip(),
        "iteration_count": iteration_count,
        "max_iterations": max_iterations,
    }


def extract_initial_task(state: Mapping[str, Any]) -> str:
    """Return the original user task without overwriting it with agent messages."""
    existing = state.get("current_task", "")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()

    messages = state.get("messages", [])
    if isinstance(messages, list):
        for msg in messages:
            if _is_human_message(msg):
                content = extract_message_content(msg).strip()
                if content:
                    return content
        if messages:
            fallback = extract_message_content(messages[0]).strip()
            if fallback:
                return fallback

    return "No task provided"


def parse_supervisor_decision(
    decision_text: str,
    *,
    has_research: bool,
    has_analysis: bool,
    has_report: bool,
) -> str:
    """Parse LLM routing output with deterministic state-aware guardrails."""
    text = (decision_text or "").strip().lower()

    if has_report:
        return "end"

    if "researcher" in text and not has_research:
        return "researcher"
    if "analyst" in text and has_research and not has_analysis:
        return "analyst"
    if "writer" in text and has_analysis and not has_report:
        return "writer"
    if "done" in text and has_research and has_analysis and has_report:
        return "end"

    # Deterministic fallback ensures forward progress without re-running finished agents
    if not has_research:
        return "researcher"
    if not has_analysis:
        return "analyst"
    if not has_report:
        return "writer"
    return "end"


def router(state: Mapping[str, Any]) -> Literal["supervisor", "researcher", "analyst", "writer", "__end__"]:
    """Route to the next agent node or terminate on completion or loop limit."""
    validated = validate_supervisor_state(state)
    next_agent = validated["next_agent"] or "supervisor"

    if validated["task_complete"] or next_agent == "end":
        return "__end__"

    if validated["iteration_count"] >= validated["max_iterations"]:
        LOGGER.warning(
            "Max iterations reached; terminating supervisor graph",
            extra={
                "structured": {
                    "iteration_count": validated["iteration_count"],
                    "max_iterations": validated["max_iterations"],
                }
            },
        )
        return "__end__"

    if next_agent in VALID_AGENTS:
        return next_agent  # type: ignore[return-value]

    LOGGER.warning(
        "Unrecognized next_agent; falling back to supervisor",
        extra={"structured": {"next_agent": next_agent}},
    )
    return "supervisor"


def create_search_tools(max_results: int = 3) -> list[Any]:
    """Create modern ``langchain_tavily.TavilySearch`` and ``write_summary`` tools."""
    from langchain_core.tools import tool

    @tool
    def write_summary(content: str) -> str:
        """Write a concise summary of the provided content."""
        if not isinstance(content, str) or not content.strip():
            raise StateValidationError("content must be a non-empty string.")
        return f"Summary of findings:\n\n{content.strip()[:500]}..."

    @tool
    def search_web(query: str) -> str:
        """Search the web for the provided query using Tavily."""
        if not isinstance(query, str) or not query.strip():
            raise StateValidationError("query must be a non-empty string.")
        api_key = get_tavily_api_key(required=True)
        _ = api_key  # Validated presence only; never logged or exposed.
        try:
            from langchain_tavily import TavilySearch
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-tavily is not installed. Install dependencies from requirements.txt."
            ) from exc
        search = TavilySearch(max_results=max_results)
        results = search.invoke(query.strip())
        return str(results)

    return [search_web, write_summary]


def _build_supervisor_prompt_text(task: str, has_research: bool, has_analysis: bool, has_report: bool) -> str:
    return (
        "You are a supervisor managing a team of agents:\n"
        "1. Researcher - Gathers information and data\n"
        "2. Analyst - Analyzes data and provides insights\n"
        "3. Writer - Creates reports and summaries\n\n"
        "Based on the current state, decide which agent should work next.\n"
        "If all work is complete, respond with 'DONE'.\n\n"
        f"Current state:\n"
        f"- Has research data: {has_research}\n"
        f"- Has analysis: {has_analysis}\n"
        f"- Has report: {has_report}\n\n"
        "Respond with ONLY the agent name (researcher/analyst/writer) or 'DONE'.\n\n"
        f"Task: {task}"
    )


def make_supervisor_agent(
    llm: Any,
    *,
    default_max_iterations: int = DEFAULT_MAX_ITERATIONS,
    logger: Optional[logging.Logger] = None,
) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    """Create the supervisor routing node using Groq LLM with safe fallbacks."""
    log = logger or LOGGER

    def supervisor_agent(state: Mapping[str, Any]) -> Dict[str, Any]:
        enriched_state = dict(state) if isinstance(state, Mapping) else state
        if isinstance(enriched_state, dict) and "max_iterations" not in enriched_state:
            enriched_state["max_iterations"] = default_max_iterations
        validated = validate_supervisor_state(enriched_state)
        task = extract_initial_task(validated)
        has_research = bool(validated["research_data"].strip())
        has_analysis = bool(validated["analysis"].strip())
        has_report = bool(validated["final_report"].strip())
        next_iteration = validated["iteration_count"] + 1

        if next_iteration > validated["max_iterations"]:
            log.warning(
                "Supervisor iteration cap reached",
                extra={"structured": {"iteration_count": next_iteration}},
            )
            return {
                "messages": [_make_ai_message("Supervisor: Max iterations reached. Ending workflow.")],
                "next_agent": "end",
                "current_task": task,
                "task_complete": True,
                "iteration_count": next_iteration,
                "max_iterations": validated["max_iterations"],
            }

        raw_decision = ""
        try:
            prompt = _build_supervisor_prompt_text(task, has_research, has_analysis, has_report)
            response = llm.invoke([_make_human_message(prompt)])
            raw_decision = extract_message_content(response)
        except Exception as exc:
            log.error(
                "Supervisor LLM decision failed; using deterministic state fallback",
                extra={"structured": {"error_type": type(exc).__name__}},
            )

        next_agent = parse_supervisor_decision(
            raw_decision,
            has_research=has_research,
            has_analysis=has_analysis,
            has_report=has_report,
        )

        status_messages = {
            "end": "Supervisor: All tasks complete! Great work team.",
            "researcher": "Supervisor: Let's start with research. Assigning to Researcher...",
            "analyst": "Supervisor: Research done. Time for analysis. Assigning to Analyst...",
            "writer": "Supervisor: Analysis complete. Let's create the report. Assigning to Writer...",
        }
        supervisor_msg = status_messages.get(next_agent, "Supervisor: Workflow complete.")

        log.info(
            "Supervisor routing decision",
            extra={
                "structured": {
                    "next_agent": next_agent,
                    "has_research": has_research,
                    "has_analysis": has_analysis,
                    "has_report": has_report,
                    "iteration": next_iteration,
                }
            },
        )
        return {
            "messages": [_make_ai_message(supervisor_msg)],
            "next_agent": next_agent,
            "current_task": task,
            "task_complete": next_agent == "end",
            "iteration_count": next_iteration,
            "max_iterations": validated["max_iterations"],
        }

    return supervisor_agent


def make_researcher_agent(llm: Any, *, logger: Optional[logging.Logger] = None) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    """Create the Researcher worker node."""
    log = logger or LOGGER

    def researcher_agent(state: Mapping[str, Any]) -> Dict[str, Any]:
        validated = validate_supervisor_state(state)
        task = extract_initial_task(validated)
        research_prompt = (
            f"As a research specialist, provide comprehensive information about: {task}\n\n"
            "Include:\n"
            "1. Key facts and background\n"
            "2. Current trends or developments\n"
            "3. Important statistics or data points\n"
            "4. Notable examples or case studies\n\n"
            "Be concise but thorough."
        )
        try:
            research_response = llm.invoke([_make_human_message(research_prompt)])
            research_data = extract_message_content(research_response).strip()
            if not research_data:
                raise RuntimeError("Researcher LLM returned empty content.")
        except Exception as exc:
            log.error(
                "Researcher agent failed",
                extra={"structured": {"error_type": type(exc).__name__}},
            )
            raise RuntimeError(f"Researcher agent failed: {exc}") from exc

        preview = research_data[:500]
        agent_message = f"Researcher: Completed research on '{task}'.\n\nKey findings:\n{preview}"
        log.info(
            "Researcher agent completed",
            extra={"structured": {"chars": len(research_data)}},
        )
        return {
            "messages": [_make_ai_message(agent_message)],
            "research_data": research_data,
            "current_task": task,
            "next_agent": "supervisor",
        }

    return researcher_agent


def make_analyst_agent(llm: Any, *, logger: Optional[logging.Logger] = None) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    """Create the Analyst worker node."""
    log = logger or LOGGER

    def analyst_agent(state: Mapping[str, Any]) -> Dict[str, Any]:
        validated = validate_supervisor_state(state)
        research_data = validated["research_data"].strip()
        if not research_data:
            raise StateValidationError("Analyst requires non-empty 'research_data' in state.")
        task = extract_initial_task(validated)

        analysis_prompt = (
            "As a data analyst, analyze this research data and provide insights:\n\n"
            f"Research Data:\n{research_data}\n\n"
            "Provide:\n"
            "1. Key insights and patterns\n"
            "2. Strategic implications\n"
            "3. Risks and opportunities\n"
            "4. Recommendations\n\n"
            f"Focus on actionable insights related to: {task}"
        )
        try:
            analysis_response = llm.invoke([_make_human_message(analysis_prompt)])
            analysis = extract_message_content(analysis_response).strip()
            if not analysis:
                raise RuntimeError("Analyst LLM returned empty content.")
        except Exception as exc:
            log.error(
                "Analyst agent failed",
                extra={"structured": {"error_type": type(exc).__name__}},
            )
            raise RuntimeError(f"Analyst agent failed: {exc}") from exc

        preview = analysis[:400]
        agent_message = f"Analyst: Completed analysis.\n\nTop insights:\n{preview}"
        log.info("Analyst agent completed", extra={"structured": {"chars": len(analysis)}})
        return {
            "messages": [_make_ai_message(agent_message)],
            "analysis": analysis,
            "current_task": task,
            "next_agent": "supervisor",
        }

    return analyst_agent


def make_writer_agent(
    llm: Any,
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    logger: Optional[logging.Logger] = None,
) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    """Create the Writer worker node."""
    log = logger or LOGGER

    def writer_agent(state: Mapping[str, Any]) -> Dict[str, Any]:
        validated = validate_supervisor_state(state)
        research_data = validated["research_data"].strip()
        analysis = validated["analysis"].strip()
        if not research_data and not analysis:
            raise StateValidationError("Writer requires 'research_data' or 'analysis' in state.")
        task = extract_initial_task(validated)

        writing_prompt = (
            "As a professional writer, create an executive report based on:\n\n"
            f"Task: {task}\n\n"
            f"Research Findings:\n{research_data[:max_context_chars]}\n\n"
            f"Analysis:\n{analysis[:max_context_chars]}\n\n"
            "Create a well-structured report with:\n"
            "1. Executive Summary\n"
            "2. Key Findings\n"
            "3. Analysis & Insights\n"
            "4. Recommendations\n"
            "5. Conclusion\n\n"
            "Keep it professional and concise."
        )
        try:
            report_response = llm.invoke([_make_human_message(writing_prompt)])
            report = extract_message_content(report_response).strip()
            if not report:
                raise RuntimeError("Writer LLM returned empty content.")
        except Exception as exc:
            log.error(
                "Writer agent failed",
                extra={"structured": {"error_type": type(exc).__name__}},
            )
            raise RuntimeError(f"Writer agent failed: {exc}") from exc

        separator = "=" * 50
        final_report = (
            f"\nFINAL REPORT\n{separator}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Topic: {task}\n{separator}\n\n"
            f"{report}\n\n{separator}\n"
            "Report compiled by Multi-Agent AI System powered by Groq\n"
        )
        log.info("Writer agent completed", extra={"structured": {"chars": len(final_report)}})
        return {
            "messages": [_make_ai_message("Writer: Report complete! See final_report in state.")],
            "final_report": final_report,
            "current_task": task,
            "next_agent": "supervisor",
            "task_complete": True,
        }

    return writer_agent


def build_sequential_workflow(
    llm: Optional[Any] = None,
    tools: Optional[Sequence[Any]] = None,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    checkpointer: Optional[Any] = None,
    use_memory: bool = True,
) -> Any:
    """Compile the sequential multi-agent graph with tool routing.

    Flow: ``START -> researcher -> (tools -> researcher | writer) -> END``
    """
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    class AgentState(MessagesState):
        next_agent: str

    active_llm = llm if llm is not None else init_groq_llm(model=model)
    active_tools = list(tools) if tools is not None else create_search_tools()
    researcher_llm = active_llm.bind_tools(active_tools) if hasattr(active_llm, "bind_tools") else active_llm

    def seq_researcher(state: dict[str, Any]) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            raise StateValidationError("State 'messages' must not be empty.")
        sys_msg = _make_system_message(
            "You are a researcher agent that searches the web for information. "
            "Use the search_web tool when live data is required."
        )
        response = researcher_llm.invoke([sys_msg] + messages)
        return {"messages": [response], "next_agent": "writer"}

    def seq_writer(state: dict[str, Any]) -> dict[str, Any]:
        messages = state.get("messages", [])
        sys_msg = _make_system_message(
            "You are a technical writer. Review the conversation and create a clear, concise summary."
        )
        response = active_llm.invoke([sys_msg] + messages)
        return {"messages": [response], "next_agent": "end"}

    def route_after_researcher(state: dict[str, Any]) -> str:
        messages = state.get("messages", [])
        if messages and getattr(messages[-1], "tool_calls", None):
            return "tools"
        return "writer"

    active_checkpointer = checkpointer
    if active_checkpointer is None and use_memory:
        active_checkpointer = get_checkpointer("memory")

    workflow = StateGraph(AgentState)
    workflow.add_node("researcher", seq_researcher)
    workflow.add_node("tools", ToolNode(active_tools))
    workflow.add_node("writer", seq_writer)

    workflow.add_edge(START, "researcher")
    workflow.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {"tools": "tools", "writer": "writer"},
    )
    workflow.add_edge("tools", "researcher")
    workflow.add_edge("writer", END)

    compiled = workflow.compile(checkpointer=active_checkpointer)
    LOGGER.info(
        "Compiled sequential multi-agent workflow",
        extra={"structured": {"has_checkpointer": active_checkpointer is not None}},
    )
    return compiled


def build_supervisor_workflow(
    llm: Optional[Any] = None,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    checkpointer: Optional[Any] = None,
    use_memory: bool = True,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> Any:
    """Compile the supervised multi-agent workflow with ``MemorySaver`` by default.

    Flow: ``supervisor -> router -> researcher / analyst / writer / END``
    """
    from langgraph.graph import END, MessagesState, StateGraph

    class SupervisorState(MessagesState):
        next_agent: str
        research_data: str
        analysis: str
        final_report: str
        task_complete: bool
        current_task: str
        iteration_count: int
        max_iterations: int

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise StateValidationError("max_iterations must be a positive integer.")

    active_llm = llm if llm is not None else init_groq_llm(model=model)
    active_checkpointer = checkpointer
    if active_checkpointer is None and use_memory:
        active_checkpointer = get_checkpointer("memory")

    workflow = StateGraph(SupervisorState)
    workflow.add_node("supervisor", make_supervisor_agent(active_llm, default_max_iterations=max_iterations))
    workflow.add_node("researcher", make_researcher_agent(active_llm))
    workflow.add_node("analyst", make_analyst_agent(active_llm))
    workflow.add_node("writer", make_writer_agent(active_llm))

    workflow.set_entry_point("supervisor")
    route_map = {
        "supervisor": "supervisor",
        "researcher": "researcher",
        "analyst": "analyst",
        "writer": "writer",
        END: END,
    }
    for node in VALID_AGENTS:
        workflow.add_conditional_edges(node, router, route_map)

    compiled = workflow.compile(checkpointer=active_checkpointer)
    LOGGER.info(
        "Compiled supervisor multi-agent workflow",
        extra={
            "structured": {
                "has_checkpointer": active_checkpointer is not None,
                "max_iterations": max_iterations,
            }
        },
    )
    return compiled


def invoke_supervisor_workflow(
    graph: Any,
    task: str,
    *,
    thread_id: str = DEFAULT_THREAD_ID,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> dict[str, Any]:
    """Validate task & ``thread_id``, then invoke the compiled supervisor workflow."""
    validated_messages = validate_messages_input(task)
    task_text = extract_message_content(validated_messages[0]).strip()
    config = build_thread_config(thread_id)
    initial_state: dict[str, Any] = {
        "messages": [_make_human_message(task_text)],
        "next_agent": "supervisor",
        "research_data": "",
        "analysis": "",
        "final_report": "",
        "task_complete": False,
        "current_task": task_text,
        "iteration_count": 0,
        "max_iterations": max_iterations,
    }
    LOGGER.info(
        "Invoking supervisor workflow",
        extra={"structured": {"thread_id": config["configurable"]["thread_id"]}},
    )
    return graph.invoke(initial_state, config=config)
