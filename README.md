# Learning LangGraph

Run any lesson with:  `.venv\Scripts\python <file>.py`

| # | File | Concept |
|---|------|---------|
| 1 | `01_first_graph.py` | State, nodes, edges, START/END, compile, invoke |
| 2 | `02_conditional_and_loops.py` | Conditional routing, loops, reducers, `stream()` |
| 3 | `03_memory_checkpointer.py` | Checkpointers, `thread_id`, `MessagesState` (chat memory) |
| 4 | `04_human_in_the_loop.py` | `interrupt()` + `Command(resume=...)` |
| 5 | `05_tool_calling_agent.py` | Real LLM (Claude) + tools: the ReAct agent loop (demo mode without an API key) |
| 6 | `06_multi_agent_supervisor.py` | Multi-agent: supervisor + specialist subgraphs, `Command(goto=...)`, structured output |
| 7 | `07_persistence_time_travel.py` | `SqliteSaver` (memory survives restarts), time travel: history, replay, fork |
| 8 | `08_streaming_tokens.py` | Streaming: `get_stream_writer()`, `stream_mode="custom"`, word-by-word chat with tool status |
| 9 | `09_parallel_branches.py` | Parallel: fan-out/fan-in, reducers for parallel writes, `Send()` map-reduce |
| 10 | `10_web_api.py` | FastAPI web API: JSON + streaming (SSE) endpoints, per-user `thread_id`, browser chat page |

## Mental model
```
State  = shared dict that flows through the graph
Node   = function(state) -> partial update
Edge   = what runs next (fixed, or chosen by a router function)
Reducer= how an update merges into the state (overwrite by default, or append, etc.)
Checkpointer = saves state each step -> memory, pause/resume, time-travel
```

## Each lesson ends with a "TRY THIS" exercise. Do it before moving on.

Official docs: https://docs.langchain.com/oss/python/langgraph/overview
