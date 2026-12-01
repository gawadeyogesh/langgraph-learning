"""
LESSON 2 — Conditional edges, loops, and reducers
==================================================
Real agents make DECISIONS and REPEAT. Two new tools:

  * add_conditional_edges(source, router_fn)
        router_fn looks at the state and returns the NAME of the next node.
  * Reducers: Annotated[list, operator.add]
        Normally a node's return value OVERWRITES a key. With a reducer,
        LangGraph COMBINES the old and new values (here: appends to a list).

This example is a "guess the number" loop: keep guessing until correct.

Run:  .venv/Scripts/python 02_conditional_and_loops.py
"""
import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    target: int
    low: int
    high: int
    guess: int
    history: Annotated[list[str], operator.add]  # reducer: append, don't overwrite


def guess(state: State) -> dict:
    g = (state["low"] + state["high"]) // 2  # binary search
    return {"guess": g, "history": [f"guessed {g}"]}


def adjust(state: State) -> dict:
    if state["guess"] < state["target"]:
        return {"low": state["guess"] + 1, "history": ["too low"]}
    return {"high": state["guess"] - 1, "history": ["too high"]}


# Router: returns the name of the next node (or END)
def check(state: State) -> Literal["adjust", "__end__"]:
    if state["guess"] == state["target"]:
        return END
    return "adjust"


builder = StateGraph(State)
builder.add_node("guess", guess)
builder.add_node("adjust", adjust)

builder.add_edge(START, "guess")
builder.add_conditional_edges("guess", check)  # decision point
builder.add_edge("adjust", "guess")            # loop back!

graph = builder.compile()

result = graph.invoke({"target": 73, "low": 1, "high": 100, "history": []})
print("Found:", result["guess"])
print("Steps:", result["history"])

# stream() shows each node's update as it happens — great for debugging
print("\n--- streaming ---")
for step in graph.stream({"target": 10, "low": 1, "high": 100, "history": []}):
    print(step)

# TRY THIS: add a "max_tries" key and route to END (with a "gave up"
# message) if the loop runs too many times.
