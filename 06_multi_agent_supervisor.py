"""
LESSON 6 — Multi-agent: a supervisor and specialist agents
===========================================================
One agent with many tools gets confused. Instead, split the work:

                  +--------------+
       START ---> |  supervisor  | ---> END (final answer)
                  +--------------+
                    |    ^    |   ^
           Command  v    |    v   |  (workers report back)
              +------------+  +--------+
              | researcher |  |  math  |     <- each is its OWN graph
              +------------+  +--------+        (a subgraph from lesson 5)

New ideas in this lesson:
  1. SUBGRAPHS  - a compiled graph used inside another graph. Each worker
                  is a full agent/tools loop (lesson 5) built by one factory.
  2. Command(goto=...)  - a node can choose the next node itself, instead of
                  using a separate router function. The supervisor does this.
  3. STRUCTURED OUTPUT  - the supervisor answers in strict JSON
                  ({"next": ..., "instruction": ...}) so routing never breaks.
  4. recursion_limit  - a safety cap on how many steps the graph may run.

Same setup as lesson 5: with $env:ANTHROPIC_API_KEY set it uses real Claude,
otherwise DEMO mode with a scripted fake model.

Run:  .venv/Scripts/python 06_multi_agent_supervisor.py
"""
import json
import operator
import os
from types import SimpleNamespace
from typing import Annotated, Literal, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

MODEL = "claude-opus-5-5"
WORKERS = ["researcher", "math"]


# ================================================================ tools ====
def get_weather(city: str) -> str:
    fake = {"pune": "31°C, sunny", "mumbai": "29°C, humid", "delhi": "18°C, hazy"}
    return fake.get(city.lower(), f"No weather data for {city}.")


def calculator(expression: str) -> str:
    if not set(expression) <= set("0123456789+-*/(). "):
        return "Error: only numbers and + - * / ( ) are allowed."
    return str(eval(expression))  # safe: input restricted to arithmetic chars


def schema(name, description, field):
    return {
        "name": name, "description": description, "strict": True,
        "input_schema": {"type": "object", "properties": {field: {"type": "string"}},
                         "required": [field], "additionalProperties": False},
    }


# ================================================================ model ====
def make_llm():
    """llm(system, messages, tools=None, json_schema=None) -> response."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()

        def call(system, messages, tools=None, json_schema=None):
            extra = {}
            if tools:
                extra["tools"] = tools
            if json_schema:  # structured output: reply is guaranteed to match
                extra["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}
            return client.beta.messages.create(
                model=MODEL, max_tokens=16000, system=system, messages=messages,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **extra)
        return call, "REAL Claude"
    return fake_llm, "DEMO (fake model, no API key)"


def fake_llm(system, messages, tools=None, json_schema=None):
    """Scripted stand-in for Claude so the lesson runs without a key."""
    B = SimpleNamespace
    text = lambda t: B(type="text", text=t)
    if json_schema:  # --- supervisor
        seen = messages[-1]["content"]
        if "[researcher]" not in seen:
            d = {"next": "researcher", "instruction": "Get the weather in Pune and Delhi."}
        elif "[math]" not in seen:
            d = {"next": "math", "instruction": "Compute 31 - 18 (Pune minus Delhi, °C)."}
        else:
            d = {"next": "FINISH", "instruction": "Pune is 31°C and sunny, Delhi is 18°C "
                 "and hazy, so Pune is 13°C warmer."}
        return B(stop_reason="end_turn", content=[text(json.dumps(d))])
    if len(messages) == 1:  # --- worker, first turn: ask for tools
        calls = ([("get_weather", {"city": "Pune"}), ("get_weather", {"city": "Delhi"})]
                 if "researcher" in system else [("calculator", {"expression": "31 - 18"})])
        return B(stop_reason="tool_use", content=[
            B(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(calls)])
    results = ", ".join(b["content"] for b in messages[-1]["content"])  # --- worker, answer
    return B(stop_reason="end_turn", content=[text(f"Results: {results}")])


llm, MODE = make_llm()


# ===================================================== worker subgraphs ====
class WorkerState(TypedDict):
    messages: Annotated[list, operator.add]
    last_stop: str


def make_worker(name: str, system: str, tool_fns: dict, tool_schemas: list):
    """Factory: builds lesson 5's agent<->tools loop as a reusable graph."""

    def agent(state: WorkerState) -> dict:
        r = llm(system, state["messages"], tools=tool_schemas)
        if r.stop_reason == "refusal":
            return {"last_stop": "refusal"}
        return {"messages": [{"role": "assistant", "content": r.content}],
                "last_stop": r.stop_reason}

    def tools(state: WorkerState) -> dict:
        results = []
        for b in state["messages"][-1]["content"]:
            if b.type != "tool_use":
                continue
            try:
                out, err = tool_fns[b.name](**b.input), False
            except Exception as e:
                out, err = f"Error: {e}", True
            print(f"      [{name}] tool {b.name}({json.dumps(b.input)}) -> {out}")
            results.append({"type": "tool_result", "tool_use_id": b.id,
                            "content": out, "is_error": err})
        return {"messages": [{"role": "user", "content": results}]}

    g = StateGraph(WorkerState)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if s["last_stop"] == "tool_use" else END)
    g.add_edge("tools", "agent")
    return g.compile()


researcher_graph = make_worker(
    "researcher", "You are a researcher. Use get_weather to look up facts. Be brief.",
    {"get_weather": get_weather},
    [schema("get_weather", "Get the current weather for a city.", "city")])

math_graph = make_worker(
    "math", "You are a math expert. Always use the calculator. Be brief.",
    {"calculator": calculator},
    [schema("calculator", "Evaluate an arithmetic expression like '2*(3+4)'.", "expression")])


# ===================================================== supervisor graph ====
class TeamState(TypedDict):
    question: str
    work_log: Annotated[list[str], operator.add]  # what each worker reported
    instruction: str                               # current task for a worker
    answer: str


SUPERVISOR_SYSTEM = (
    "You are a supervisor managing two workers:\n"
    "- researcher: looks up weather for cities\n"
    "- math: does arithmetic\n"
    "Pick ONE worker at a time and give it a short, specific instruction. "
    "When the work log contains everything needed, choose FINISH and put the "
    "final answer for the user in 'instruction'."
)

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "next": {"type": "string", "enum": WORKERS + ["FINISH"]},
        "instruction": {"type": "string"},
    },
    "required": ["next", "instruction"],
    "additionalProperties": False,
}


def supervisor(state: TeamState) -> Command[Literal["researcher", "math", "__end__"]]:
    log = "\n".join(state["work_log"]) or "(nothing yet)"
    prompt = f"User question: {state['question']}\n\nWork log:\n{log}"
    r = llm(SUPERVISOR_SYSTEM, [{"role": "user", "content": prompt}], json_schema=ROUTE_SCHEMA)
    if r.stop_reason == "refusal":
        return Command(goto=END, update={"answer": "The supervisor declined this request."})

    decision = json.loads(next(b.text for b in r.content if b.type == "text"))
    print(f"[supervisor] -> {decision['next']}: {decision['instruction']}")
    if decision["next"] == "FINISH":
        return Command(goto=END, update={"answer": decision["instruction"]})
    # Command = "update the state AND jump to this node" in one return value.
    return Command(goto=decision["next"], update={"instruction": decision["instruction"]})


def run_worker(name: str, worker_graph):
    """Wraps a subgraph as a node: give it the instruction, log its answer."""
    def node(state: TeamState) -> dict:
        out = worker_graph.invoke({"messages": [{"role": "user", "content": state["instruction"]}]})
        last = out["messages"][-1]
        reply = ("".join(b.text for b in last["content"] if b.type == "text")
                 if last["role"] == "assistant" else "(no answer)")
        print(f"   [{name}] reports: {reply}")
        return {"work_log": [f"[{name}]: {reply}"]}
    return node


builder = StateGraph(TeamState)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", run_worker("researcher", researcher_graph))
builder.add_node("math", run_worker("math", math_graph))
builder.add_edge(START, "supervisor")
builder.add_edge("researcher", "supervisor")  # workers always report back
builder.add_edge("math", "supervisor")
# No edges OUT of supervisor: its Command(goto=...) decides at runtime.
team = builder.compile()


# ================================================================== run ====
if __name__ == "__main__":
    print(f"Mode: {MODE}\n")
    question = "How much warmer is Pune than Delhi right now, in °C?"
    print("User:", question, "\n")

    result = team.invoke(
        {"question": question, "work_log": []},
        {"recursion_limit": 15},  # stop runaway loops between agents
    )
    print("\nFinal answer:", result["answer"])

    print("\n--- graph (paste into https://mermaid.live) ---")
    print(team.get_graph().draw_mermaid())

# TRY THIS:
#  1. Add a third worker "writer" that turns the work log into a short
#     poem. Add it to WORKERS, the system prompt, and the graph.
#  2. Ask a question that needs NO tools ("What is LangGraph?") and see if
#     the supervisor goes straight to FINISH (real Claude only).
#  3. Put interrupt() (lesson 4) in supervisor() to approve each delegation.
