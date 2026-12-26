<div align="center">

# LangGraph Agentic AI Workspace

### Conversational, Human-in-the-Loop, and Supervised Multi-Agent Workflows Powered by Groq

[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-000000?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-F55036?style=for-the-badge)](https://groq.com)
[![Tavily](https://img.shields.io/badge/Tavily-Search_API-4F46E5?style=for-the-badge)](https://tavily.com)

</div>

---

## Project Overview

**LangGraph-Ai-Agent** demonstrates three progressive LangGraph orchestration patterns using **Groq** (`groq:llama-3.3-70b-versatile`) as the inference provider and **Tavily** for optional web search grounding:

1. **BasicChatBot** (`1-BasiChatBot/`) — Single-node chatbot, single-step tool calling, ReAct loop, `MemorySaver` conversation memory, and streaming (`stream` / `astream_events`).
2. **HumanAssistance** (`HumanAssitance/`) — Human-in-the-Loop tool execution using LangGraph `interrupt()` and `Command(resume=...)` backed by `MemorySaver`.
3. **MultiAgents** (`MultiAgents/`) — Both a sequential Researcher → Tools → Writer handoff graph and a supervised Researcher / Analyst / Writer multi-agent system with state validation, `current_task` preservation, loop protection, and checkpointing.

> **Note on folder names:** `1-BasiChatBot/` and `HumanAssitance/` retain their original names to preserve backward compatibility with existing notebook links and git history.

---

## Architecture

### System Overview

```mermaid
flowchart TD
    User([User Input]) --> Common["common.py\nEnv Validation · Logging · Groq LLM · Checkpointer"]
    Common --> M1["1-BasiChatBot\nBasic / Tool / ReAct / Memory"]
    Common --> M2["HumanAssitance\nHuman-in-the-Loop Interrupts"]
    Common --> M3["MultiAgents\nSequential & Supervisor Teams"]
```

### 1. BasicChatBot Workflows

```mermaid
flowchart LR
    START([START]) --> CB[chatbot] --> END1([END])
```

ReAct tool loop variant:

```mermaid
flowchart LR
    START([START]) --> LLM[chatbot / tool_calling_llm]
    LLM -->|tool call| TOOLS[ToolNode: TavilySearch, multiply]
    TOOLS --> LLM
    LLM -->|no tool call| END([END])
```

### 2. HumanAssistance Workflow

```mermaid
flowchart LR
    START([START]) --> CHAT[chatbot]
    CHAT -->|tools_condition: tool call| TOOLS["ToolNode\n(TavilySearch, human_assistance)"]
    TOOLS -->|interrupt & Command resume| CHAT
    CHAT -->|tools_condition: final response| END([END])
```

### 3. MultiAgents Workflows

**Sequential Handoff (with tool execution wired):**

```mermaid
flowchart LR
    START([START]) --> R[researcher]
    R -->|tool_calls| T["ToolNode\n(search_web, write_summary)"]
    T --> R
    R -->|no tool_calls| W[writer]
    W --> END([END])
```

**Supervised Multi-Agent System (with `MemorySaver` + loop guard):**

```mermaid
flowchart TD
    START([START]) --> SUP[supervisor]
    SUP --> ROUTER{router}
    ROUTER -->|researcher| RES[researcher]
    ROUTER -->|analyst| ANA[analyst]
    ROUTER -->|writer| WRI[writer]
    ROUTER -->|DONE / max_iterations| END([END])
    RES --> SUP
    ANA --> SUP
    WRI --> SUP
```

---

## Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Orchestration** | `langgraph>=1.2.4` | `StateGraph`, conditional routing, `ToolNode`, `interrupt`, `MemorySaver` |
| **LLM Abstraction** | `langchain>=1.3.4` | `init_chat_model`, `@tool`, message types, prompt templates |
| **LLM Provider** | `langchain-groq>=1.1.3` | Groq inference (`groq:llama-3.3-70b-versatile`) |
| **Web Search** | `langchain-tavily>=0.2.18` | Grounded search (replaced deprecated `langchain_community` Tavily wrapper) |
| **Config & Secrets** | `python-dotenv>=1.2.2` | `.env` loading with explicit validation in `common.py` |
| **Observability** | Python `logging` + `langsmith>=0.8.9` | Structured key=value logging + optional LangSmith tracing |
| **Testing & Lint** | `pytest`, `ruff` (optional `dev` extra) | Mocked unit & graph tests with no API key required |

---

## Repository Structure

```text
LangGraph-Ai-Agent/
├── common.py                         # Shared env validation, structured logging, Groq init, checkpointer helpers
├── main.py                           # Unified CLI entrypoint (--module check|basic|human|multi)
├── 1-BasiChatBot/
│   ├── 1-basicchatbot.ipynb          # Fixed interactive notebook (basic, tools, ReAct, memory, streaming)
│   └── chatbot.py                    # Modular Python implementation
├── HumanAssitance/
│   ├── HumaninLoop.ipynb             # Fixed interactive notebook (interrupt & resume)
│   └── human_assistance.py           # Modular Python implementation
├── MultiAgents/
│   ├── Agents.ipynb                  # Fixed interactive notebook (sequential + supervisor)
│   └── multi_agents.py               # Modular Python implementation
├── tests/
│   ├── conftest.py                   # Mocked LLMs and dynamic module loaders
│   ├── test_common.py                # Env validation, logging, LLM init, checkpointer tests
│   ├── test_basic_chatbot.py         # Tool validation, node errors, thread config, memory tests
│   ├── test_human_assistance.py      # Resume payload validation, tool binding, interrupt tests
│   └── test_multi_agents.py          # State validation, routing, topic preservation, error & loop tests
├── .env.example                      # Safe template for required environment variables
├── pyproject.toml                    # Package metadata, dependencies, optional sqlite & dev extras
├── requirements.txt                  # Pip-compatible dependency list
└── README.md
```

---

## Module Descriptions

- **`common.py`**: Centralizes `validate_env_vars()`, `require_groq_api_key()`, `get_tavily_api_key()`, `init_groq_llm()` (enforcing `groq:` provider), `build_thread_config()`, `validate_messages_input()`, structured logging (`setup_logger`), and checkpointer creation (`get_checkpointer("memory")` default + optional `sqlite_checkpointer(db_path)` context manager).
- **`1-BasiChatBot/chatbot.py`**: Provides `multiply()`, `create_default_tools()`, `make_chatbot_node()`, `build_basic_graph()`, `build_tool_graph(react_loop=...)`, and `invoke_with_thread()`.
- **`HumanAssitance/human_assistance.py`**: Provides `extract_human_response_data()`, `create_human_assistance_tool()`, `bind_tools_safely()` (attempts `parallel_tool_calls=False`), `build_human_assistance_graph()`, `run_with_thread()`, and `resume_with_human_response()`.
- **`MultiAgents/multi_agents.py`**: Provides `validate_supervisor_state()`, `extract_initial_task()`, `parse_supervisor_decision()`, `router()`, agent node factories (`make_supervisor_agent`, `make_researcher_agent`, `make_analyst_agent`, `make_writer_agent`), `build_sequential_workflow()`, `build_supervisor_workflow()`, and `invoke_supervisor_workflow()`.

---

## Installation

### Prerequisites

- Python **3.13+** (as specified in `.python-version` and `pyproject.toml`; core `.py` modules and unit tests also support Python 3.10+)
- A **Groq API Key** from [console.groq.com](https://console.groq.com)
- Optional: a **Tavily API Key** from [tavily.com](https://tavily.com) for web search tools

### Setup

```bash
git clone <your-repo-url>
cd LangGraph-Ai-Agent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
# Optional dev tools (pytest, ruff):
pip install pytest ruff
# Optional persistent SQLite checkpointing:
pip install langgraph-checkpoint-sqlite
```

---

## Environment Configuration

Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
LOG_LEVEL=INFO
```

Validate your setup without exposing any secret values:

```bash
python main.py --module check
```

---

## Execution Instructions

### CLI

```bash
# Check environment configuration
python main.py --module check

# BasicChatBot (ReAct + MemorySaver)
python main.py --module basic --prompt "Multiply 6 by 7" --thread-id demo-1

# HumanAssistance (Human-in-the-Loop)
python main.py --module human --prompt "I need expert advice on AI agents" --thread-id hil-1

# MultiAgents (Supervisor team + MemorySaver)
python main.py --module multi --prompt "What are the benefits and risks of AI in healthcare?" --thread-id multi-1
```

### Jupyter Notebooks

Launch Jupyter and open any of the three preserved notebooks:

- [1-basicchatbot.ipynb](./1-BasiChatBot/1-basicchatbot.ipynb)
- [HumaninLoop.ipynb](./HumanAssitance/HumaninLoop.ipynb)
- [Agents.ipynb](./MultiAgents/Agents.ipynb)

---

## Memory & Persistence (Optional SQLite Checkpointing)

All three modules now compile with `MemorySaver` by default, retaining conversation and workflow state per `thread_id` within the **same Python process**. State does **not** survive process restarts with `MemorySaver`.

For persistent storage across restarts, install `langgraph-checkpoint-sqlite` (`pip install langgraph-checkpoint-sqlite`) and use the optional context manager provided in `common.py`:

```python
from common import sqlite_checkpointer
from multi_agents import build_supervisor_workflow, invoke_supervisor_workflow

with sqlite_checkpointer("checkpoints.sqlite") as checkpointer:
    graph = build_supervisor_workflow(checkpointer=checkpointer)
    result = invoke_supervisor_workflow(graph, "Analyze AI trends", thread_id="session-1")
```

---

## Testing

Tests use mocked LLM responses and do **not** require a real `GROQ_API_KEY` or `TAVILY_API_KEY`.

```bash
pytest -v
```

- Pure unit tests (environment validation, structured logging, input/state validation, routing, topic preservation, error handling, and mocked agent pipelines) run with only `pytest` installed.
- Graph compilation and `MemorySaver` / interrupt integration tests are guarded with `pytest.importorskip("langgraph")` so they execute automatically when `langgraph` and `langchain-core` are installed and cleanly skip otherwise.

---

## Known Limitations

- **In-memory default persistence:** `MemorySaver` stores checkpoints in RAM only; state is lost when the process or notebook kernel restarts unless you opt into `sqlite_checkpointer`.
- **Legacy folder names:** `1-BasiChatBot/` and `HumanAssitance/` retain original typos to avoid breaking existing references.
- **Notebook execution environment:** Live notebook execution requires `GROQ_API_KEY` (and `TAVILY_API_KEY` for web search cells).
- **No live-API CI tests:** `.github/workflows/ci.yml` runs linting, all mocked unit/integration tests, and notebook syntax checks on Python 3.13 without requiring secrets. Live Groq/Tavily API smoke tests must be run manually with configured keys.
