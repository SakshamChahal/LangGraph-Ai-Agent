"""Human-in-the-Loop module refactored from ``HumanAssitance/HumaninLoop.ipynb``.

Preserves the exact graph structure:
    ``START -> chatbot -> conditional routing (tools_condition) -> tools / END``
    ``tools -> chatbot``

Adds:
- Environment loading & ``GROQ_API_KEY`` validation (optional ``TAVILY_API_KEY``)
- Structured logging
- Validation of human resume payloads returned by ``interrupt()``
- Attempted disabling of parallel tool calls to match the interrupt safety comment
- Clean ``run_with_thread`` and ``resume_with_human_response`` helpers
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Mapping, Optional, Sequence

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

LOGGER = setup_logger("langgraph_ai_agent.human_assistance")


def extract_human_response_data(human_response: Any) -> str:
    """Validate and extract string feedback from a resumed ``interrupt()`` payload."""
    if isinstance(human_response, str):
        cleaned = human_response.strip()
        if not cleaned:
            raise StateValidationError("Human assistance response must not be empty.")
        return cleaned

    if isinstance(human_response, Mapping):
        if "data" not in human_response:
            raise StateValidationError(
                "Human assistance resume payload must be a dict containing a 'data' key."
            )
        data = human_response["data"]
        if not isinstance(data, str) or not data.strip():
            raise StateValidationError(
                "Human assistance resume payload 'data' must be a non-empty string."
            )
        return data.strip()

    raise StateValidationError(
        f"Unsupported human_response type: {type(human_response).__name__}. "
        "Expected a dict with 'data' or a non-empty string."
    )


def create_human_assistance_tool(interrupt_fn: Optional[Callable[[dict[str, Any]], Any]] = None) -> Any:
    """Build the ``human_assistance`` tool using LangGraph's ``interrupt``."""
    from langchain_core.tools import tool

    if interrupt_fn is None:
        from langgraph.types import interrupt as _interrupt

        interrupt_fn = _interrupt

    @tool
    def human_assistance(query: str) -> str:
        """Request assistance from a human."""
        if not isinstance(query, str) or not query.strip():
            raise StateValidationError("human_assistance query must be a non-empty string.")
        LOGGER.info("Requesting human assistance interrupt")
        human_response = interrupt_fn({"query": query.strip()})
        return extract_human_response_data(human_response)

    return human_assistance


def create_default_tools(max_results: int = 2, *, require_tavily: bool = False) -> list[Any]:
    """Create the default tools: optional ``TavilySearch`` + ``human_assistance``."""
    tools: list[Any] = [create_human_assistance_tool()]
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
            "TAVILY_API_KEY not set; continuing with human_assistance tool only"
        )
    return tools


def bind_tools_safely(llm: Any, tools: Sequence[Any]) -> Any:
    """Bind tools and disable parallel tool calling when supported.

    Disabling parallel tool calls prevents duplicate tool invocations when
    resuming from an interrupt inside ``ToolNode``.
    """
    if not hasattr(llm, "bind_tools"):
        return llm
    try:
        return llm.bind_tools(list(tools), parallel_tool_calls=False)
    except TypeError:
        LOGGER.warning(
            "Model bind_tools does not accept parallel_tool_calls=False; falling back to default binding"
        )
        return llm.bind_tools(list(tools))


def make_chatbot_node(llm_with_tools: Any, *, logger: Optional[logging.Logger] = None) -> Callable[[dict[str, Any]], dict[str, list[Any]]]:
    """Create the Human-in-the-Loop chatbot node with validation and logging."""
    log = logger or LOGGER

    def chatbot(state: dict[str, Any]) -> dict[str, list[Any]]:
        if not isinstance(state, dict) or "messages" not in state:
            raise StateValidationError("State must be a dict containing a 'messages' key.")
        messages = state["messages"]
        if not messages:
            raise StateValidationError("State 'messages' must not be empty.")
        try:
            message = llm_with_tools.invoke(messages)
        except Exception as exc:
            log.error(
                "Human-assistance chatbot invocation failed",
                extra={"structured": {"error_type": type(exc).__name__}},
            )
            raise RuntimeError(f"Chatbot invocation failed: {exc}") from exc
        log.info(
            "Human-assistance chatbot node completed",
            extra={"structured": {"message_count": len(messages)}},
        )
        return {"messages": [message]}

    return chatbot


def build_human_assistance_graph(
    llm: Optional[Any] = None,
    tools: Optional[Sequence[Any]] = None,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    checkpointer: Optional[Any] = None,
) -> Any:
    """Compile the Human-in-the-Loop graph with ``MemorySaver`` by default.

    Graph flow:
        ``START -> chatbot -> tools_condition -> tools / END``
        ``tools -> chatbot``
    """
    from langgraph.graph import START, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition
    from typing_extensions import TypedDict

    if add_messages is None:
        raise ConfigurationError(
            "langgraph is not installed. Install dependencies from requirements.txt."
        )

    class State(TypedDict):
        messages: Annotated[list, add_messages]

    active_llm = llm if llm is not None else init_groq_llm(model=model)
    active_tools = list(tools) if tools is not None else create_default_tools()
    llm_with_tools = bind_tools_safely(active_llm, active_tools)
    active_checkpointer = checkpointer if checkpointer is not None else get_checkpointer("memory")

    graph_builder = StateGraph(State)
    graph_builder.add_node("chatbot", make_chatbot_node(llm_with_tools))
    graph_builder.add_node("tools", ToolNode(tools=active_tools))

    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")

    compiled = graph_builder.compile(checkpointer=active_checkpointer)
    LOGGER.info(
        "Compiled human-assistance graph",
        extra={
            "structured": {
                "tool_count": len(active_tools),
                "has_checkpointer": active_checkpointer is not None,
            }
        },
    )
    return compiled


def run_with_thread(graph: Any, user_input: Any, thread_id: str = DEFAULT_THREAD_ID) -> list[dict[str, Any]]:
    """Stream graph execution for a user prompt under a validated ``thread_id``."""
    messages = validate_messages_input(user_input)
    config = build_thread_config(thread_id)
    LOGGER.info(
        "Starting human-assistance run",
        extra={"structured": {"thread_id": config["configurable"]["thread_id"]}},
    )
    return list(graph.stream({"messages": messages}, config, stream_mode="values"))


def resume_with_human_response(
    graph: Any,
    human_response: str,
    thread_id: str = DEFAULT_THREAD_ID,
) -> list[dict[str, Any]]:
    """Resume an interrupted graph execution with validated human feedback."""
    from langgraph.types import Command

    validated_data = extract_human_response_data(human_response)
    config = build_thread_config(thread_id)
    command = Command(resume={"data": validated_data})
    LOGGER.info(
        "Resuming human-assistance run",
        extra={"structured": {"thread_id": config["configurable"]["thread_id"]}},
    )
    return list(graph.stream(command, config, stream_mode="values"))
