"""Unified CLI entrypoint for LangGraph-Ai-Agent.

Supports environment diagnostics (without revealing secret values) and running
any of the three preserved modules using Groq (``llama-3.3-70b-versatile``).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from common import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_THREAD_ID,
    ENV_GROQ_API_KEY,
    ENV_TAVILY_API_KEY,
    ConfigurationError,
    setup_logger,
    validate_env_vars,
)

LOGGER = setup_logger("langgraph_ai_agent.main")
ROOT_DIR = Path(__file__).resolve().parent


def _load_module(module_name: str, relative_path: str) -> Any:
    """Load a module from a directory path (handles hyphenated folder names)."""
    path = ROOT_DIR / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def check_environment() -> dict[str, bool]:
    """Validate required and optional environment variables safely."""
    status = validate_env_vars(
        required=(ENV_GROQ_API_KEY,),
        optional=(ENV_TAVILY_API_KEY,),
        logger=LOGGER,
    )
    LOGGER.info(
        "Environment check passed",
        extra={"structured": {"model": DEFAULT_GROQ_MODEL, "status": status}},
    )
    return status


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangGraph-Ai-Agent CLI")
    parser.add_argument(
        "--module",
        choices=("check", "basic", "human", "multi"),
        default="check",
        help="Select which module or check to run (default: check).",
    )
    parser.add_argument(
        "--prompt",
        default="Explain LangGraph in two sentences.",
        help="Prompt to send to the selected workflow.",
    )
    parser.add_argument(
        "--thread-id",
        default=DEFAULT_THREAD_ID,
        help="Thread ID for checkpointed conversation state.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning a process exit code."""
    args = parse_args(argv)
    try:
        if args.module == "check":
            check_environment()
            print(f"Environment OK. Default model: {DEFAULT_GROQ_MODEL}")
            return 0

        if args.module == "basic":
            mod = _load_module("basic_chatbot_mod", "1-BasiChatBot/chatbot.py")
            graph = mod.build_tool_graph(react_loop=True, use_memory=True)
            response = mod.invoke_with_thread(graph, args.prompt, thread_id=args.thread_id)
            print(response["messages"][-1].content)
            return 0

        if args.module == "human":
            mod = _load_module("human_assistance_mod", "HumanAssitance/human_assistance.py")
            graph = mod.build_human_assistance_graph()
            events = mod.run_with_thread(graph, args.prompt, thread_id=args.thread_id)
            if events and "messages" in events[-1]:
                print(events[-1]["messages"][-1].content)
            return 0

        if args.module == "multi":
            mod = _load_module("multi_agents_mod", "MultiAgents/multi_agents.py")
            graph = mod.build_supervisor_workflow(use_memory=True)
            response = mod.invoke_supervisor_workflow(graph, args.prompt, thread_id=args.thread_id)
            print(response.get("final_report", ""))
            return 0

    except ConfigurationError as exc:
        LOGGER.error("Configuration error", extra={"structured": {"error": str(exc)}})
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        LOGGER.error(
            "Execution failed",
            extra={"structured": {"module": args.module, "error_type": type(exc).__name__}},
        )
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
