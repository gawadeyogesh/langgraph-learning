"""
LESSON 5 — A real AI agent: LLM + tools (the ReAct loop)
=========================================================
This is the pattern behind almost every AI agent:

        +---------+   wants a tool?   +---------+
START ->|  agent  |------- yes ------>|  tools  |
        |  (LLM)  |<------------------| (python)|
        +---------+                   +---------+
             | no (final answer)
             v
            END

  * agent node : asks Claude what to do next. Claude either answers, or
                 asks to call one or more tools.
  * tools node : runs the Python functions Claude asked for and sends the
                 results back.
  * The conditional edge loops until Claude stops asking for tools.

Everything you learned is here: State + reducer (lesson 2's operator.add),
conditional edges and loops (lesson 2), and plain-Python nodes (lesson 1).

SETUP
  pip install anthropic                     (already done in .venv)
  set your key (PowerShell):  $env:ANTHROPIC_API_KEY = "sk-ant-..."
No key? It runs in DEMO mode with a scripted fake model so you can still
see how the graph loops.

Run:  .venv/Scripts/python 05_tool_calling_agent.py
"""
import json
import operator
import os
from types import SimpleNamespace
from typing import Annotated, Literal, TypedDict

from langgraph.graph import StateGraph, START, END

MODEL = "claude-opus-5-5"


# ---------------------------------------------------------------- tools ----
# 1) Plain Python functions the agent may call.
def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Error: only numbers and + - * / ( ) are allowed."
    return str(eval(expression))  # safe: input restricted to arithmetic chars


def get_weather(city: str) -> str:
    fake = {"pune": "31°C, sunny", "mumbai": "29°C, humid", "delhi": "18°C, hazy"}
    return fake.get(city.lower(), f"No weather data for {city}.")


TOOL_FUNCTIONS = {"calculator": calculator, "get_weather": get_weather}

# 2) Descriptions Claude reads to decide WHEN and HOW to call each tool.
TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '23 * (4 + 1)'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


# ---------------------------------------------------------------- model ----
def make_llm():
    """Real Claude if a key is set, otherwise a scripted fake for learning."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()

        def call(messages):
            return client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system="You are a helpful assistant. Use tools when they help.",
                tools=TOOL_SCHEMAS,
                messages=messages,
                # If Claude declines for safety reasons, the API retries
                # the request on a fallback model automatically.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        return call, "REAL Claude"

    def fake(messages):  # pretends to be Claude: 1st call -> tools, 2nd -> answer
        block = lambda **kw: SimpleNamespace(**kw)
        if len(messages) == 1:
            return block(stop_reason="tool_use", content=[
                block(type="text", text="Let me check both."),
                block(type="tool_use", id="t1", name="get_weather", input={"city": "Pune"}),
                block(type="tool_use", id="t2", name="calculator", input={"expression": "31 * 9 / 5 + 32"}),
            ])
        results = [b["content"] for b in messages[-1]["content"]]
        return block(stop_reason="end_turn", content=[
            block(type="text", text=f"Pune is {results[0]}, which is {results[1]}°F.")])
    return fake, "DEMO (fake model, no API key)"


llm, MODE = make_llm()


# ---------------------------------------------------------------- graph ----
class State(TypedDict):
    # Messages in Anthropic format. operator.add = append, never overwrite.
    messages: Annotated[list, operator.add]
    last_stop: str


def agent(state: State) -> dict:
    response = llm(state["messages"])
    if response.stop_reason == "refusal":
        return {"messages": [], "last_stop": "refusal"}
    # Append the FULL content (text + tool_use + any thinking blocks) unchanged.
    return {
        "messages": [{"role": "assistant", "content": response.content}],
        "last_stop": response.stop_reason,
    }


def tools(state: State) -> dict:
    last = state["messages"][-1]["content"]
    results = []
    for block in last:
        if block.type != "tool_use":
            continue
        fn = TOOL_FUNCTIONS.get(block.name)
        try:
            output = fn(**block.input) if fn else f"Unknown tool {block.name}"
            is_error = fn is None
        except Exception as e:  # tell Claude about the failure instead of crashing
            output, is_error = f"Error: {e}", True
        print(f"   tool {block.name}({json.dumps(block.input)}) -> {output}")
        results.append({"type": "tool_result", "tool_use_id": block.id,
                        "content": output, "is_error": is_error})
    # All results go back together in ONE user message.
    return {"messages": [{"role": "user", "content": results}]}


def route(state: State) -> Literal["tools", "__end__"]:
    return "tools" if state["last_stop"] == "tool_use" else END


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route)
builder.add_edge("tools", "agent")  # the loop
graph = builder.compile()


# ------------------------------------------------------------------ run ----
if __name__ == "__main__":
    print(f"Mode: {MODE}\n")
    question = "What's the weather in Pune, and what is that temperature in Fahrenheit?"
    print("User:", question)

    # stream_mode=["updates", "values"] gives us each node's update AND
    # the full state after each step, so we watch the loop and keep the end state.
    state = None
    inputs = {"messages": [{"role": "user", "content": question}]}
    for mode, data in graph.stream(inputs, stream_mode=["updates", "values"]):
        if mode == "updates":
            print(f"-> node '{next(iter(data))}' ran")
        else:
            state = data

    if state["last_stop"] == "refusal":
        print("\nClaude declined to answer.")
    else:
        answer = "".join(b.text for b in state["messages"][-1]["content"] if b.type == "text")
        print("\nAssistant:", answer)

# TRY THIS:
#  1. Add a tool `convert_currency(amount, from_code, to_code)` with fake rates
#     and ask "How much is 100 USD in INR?"
#  2. Add a checkpointer (lesson 3) so the agent remembers earlier questions.
#  3. Add interrupt() (lesson 4) in the tools node to approve each tool call.
