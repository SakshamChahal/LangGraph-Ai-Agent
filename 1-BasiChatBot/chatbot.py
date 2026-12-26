"""BasicChatBot module refactored from ``1-BasiChatBot/1-basicchatbot.ipynb``.

Preserves all original patterns:
1. Single-node basic chatbot: ``START -> chatbot -> END``
2. Tool-calling chatbot: ``START -> tool_calling_llm -> (tools / END)``
3. ReAct agent loop: ``START -> tool_calling_llm <-> tools -> END``
4. Memory-enabled execution with ``MemorySaver`` and validated ``thread_id``
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Optional, Sequence

try:
    from langgraph.graph.message import add_messages
except ImportError:
    add_messages = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common import (  # noqa: E402
    DEFAULT_GROQ_MODEL,
    DEFAULT_THREAD_ID,
    ConfigurationError,
    StateValidationError,
    build_thread_config,
    get_checkpointer,
    get_tavily_api_key,
    init_groq_llm,
    setup_logger,
    validate_messages_input,
)

LOGGER = setup_logger("langgraph_ai_agent.basic_chatbot")


def multiply(a: int, b: int) -> int:
    """Multiply two integers.

    Args:
        a: First integer.
        b: Second integer.

    Returns:
        Product ``a * b``.
    """
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("multiply requires two integer arguments (a and b).")
    return a * b


def create_default_tools(max_results: int = 2, *, require_tavily: bool = False) -> list[Any]:
    """Create the default tool list (``TavilySearch`` when configured + ``multiply``)."""
    tools: list[Any] = [multiply]
    api_key = get_tavily_api_key(required=require_tavily)
    if api_key:
        try:
            from langchain_tavily import TavilySearch
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-tavily is not installed. Install dependencies from requirements.txt."
            ) from exc
        tools.insert(0, TavilySearch(max_results=max_results))
        LOGGER.info("Loaded TavilySearch tool", extra={"structured": {"max_results": max_results}})
    else:
        LOGGER.warning(
            "TAVILY_API_KEY not set; continuing with local tools only",
            extra={"structured": {"tools": ["multiply"]}},
        )
    return tools


def make_chatbot_node(llm: Any, *, node_name: str = "chatbot", logger: Optional[logging.Logger] = None) -> Callable[[dict[str, Any]], dict[str, list[Any]]]:
    """Create a validated chatbot node callable for LangGraph."""
    log = logger or LOGGER

    def _node(state: dict[str, Any]) -> dict[str, list[Any]]:
        if not isinstance(state, dict) or "messages" not in state:
            raise StateValidationError("State must be a dict containing a 'messages' key.")
        messages = state["messages"]
        if not messages:
            raise StateValidationError("State 'messages' must not be empty.")
        try:
            response = llm.invoke(messages)
        except Exception as exc:
            log.error(
                "LLM invocation failed",
                extra={"structured": {"node": node_name, "error_type": type(exc).__name__}},
            )
            raise RuntimeError(f"LLM invocation failed in node '{node_name}': {exc}") from exc
        log.info(
            "Node completed",
            extra={"structured": {"node": node_name, "message_count": len(messages)}},
        )
        return {"messages": [response]}

    _node.__name__ = node_name
    return _node


def _get_state_type() -> Any:
    from typing_extensions import TypedDict

    if add_messages is None:
        raise ConfigurationError(
            "langgraph is not installed. Install dependencies from requirements.txt."
        )

    class State(TypedDict):
        messages: Annotated[list, add_messages]

    return State


def build_basic_graph(
    llm: Optional[Any] = None,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    checkpointer: Optional[Any] = None,
) -> Any:
    """Compile the basic single-node chatbot graph: ``START -> chatbot -> END``."""
    from langgraph.graph import END, START, StateGraph

    active_llm = llm if llm is not None else init_groq_llm(model=model)
    state_cls = _get_state_type()

    graph_builder = StateGraph(state_cls)
    graph_builder.add_node("chatbot", make_chatbot_node(active_llm, node_name="chatbot"))
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)

    compiled = graph_builder.compile(checkpointer=checkpointer)
    LOGGER.info(
        "Compiled basic chatbot graph",
        extra={"structured": {"has_checkpointer": checkpointer is not None}},
    )
    return compiled


def build_tool_graph(
    llm: Optional[Any] = None,
    tools: Optional[Sequence[Any]] = None,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    react_loop: bool = True,
    checkpointer: Optional[Any] = None,
    use_memory: bool = False,
) -> Any:
    """Compile a tool-calling or ReAct chatbot graph.

    When ``react_loop=True`` (default), tool results return to ``chatbot``:
    ``START -> chatbot <-> tools -> END``.
    When ``react_loop=False``, tool execution terminates at ``END``.
    """
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    active_llm = llm if llm is not None else init_groq_llm(model=model)
    active_tools = list(tools) if tools is not None else create_default_tools()
    llm_with_tools = active_llm.bind_tools(active_tools) if hasattr(active_llm, "bind_tools") else active_llm

    active_checkpointer = checkpointer
    if active_checkpointer is None and use_memory:
        active_checkpointer = get_checkpointer("memory")

    state_cls = _get_state_type()
    graph_builder = StateGraph(state_cls)
    graph_builder.add_node("chatbot", make_chatbot_node(llm_with_tools, node_name="chatbot"))
    graph_builder.add_node("tools", ToolNode(active_tools))

    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot" if react_loop else END)

    compiled = graph_builder.compile(checkpointer=active_checkpointer)
    LOGGER.info(
        "Compiled tool chatbot graph",
        extra={
            "structured": {
                "react_loop": react_loop,
                "tool_count": len(active_tools),
                "has_checkpointer": active_checkpointer is not None,
            }
        },
    )
    return compiled


def invoke_with_thread(
    graph: Any,
    messages: Any,
    thread_id: str = DEFAULT_THREAD_ID,
) -> dict[str, Any]:
    """Validate message input and ``thread_id``, then invoke a compiled graph."""
    validated_messages = validate_messages_input(messages)
    config = build_thread_config(thread_id)
    LOGGER.info(
        "Invoking chatbot graph",
        extra={"structured": {"thread_id": config["configurable"]["thread_id"]}},
    )
    return graph.invoke({"messages": validated_messages}, config=config)
