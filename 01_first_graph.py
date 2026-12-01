"""
LESSON 1 — Your first graph: State, Nodes, Edges
=================================================
LangGraph = a way to build programs as a GRAPH of steps.

Three core ideas:
  1. STATE  - a shared dict (TypedDict) that flows through the graph.
  2. NODES  - plain Python functions. They receive the state and return
              a dict with the keys they want to UPDATE (not the whole state).
  3. EDGES  - arrows that say which node runs next.
              START and END are special built-in nodes.

Run:  .venv/Scripts/python 01_first_graph.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# 1) Define the STATE (the "memory" passed between nodes)
class State(TypedDict):
    name: str
    greeting: str
    shout: str


# 2) Define NODES — each returns only the keys it changes
def make_greeting(state: State) -> dict:
    return {"greeting": f"Hello, {state['name']}!"}


def make_shout(state: State) -> dict:
    return {"shout": state["greeting"].upper()}


# 3) Build the graph
builder = StateGraph(State)
builder.add_node("greet", make_greeting)
builder.add_node("shout", make_shout)

builder.add_edge(START, "greet")   # start  -> greet
builder.add_edge("greet", "shout") # greet  -> shout
builder.add_edge("shout", END)     # shout  -> end

graph = builder.compile()  # turns the blueprint into a runnable app

# 4) Run it
result = graph.invoke({"name": "Ajinkya"})
print(result)

# Bonus: see the graph structure as a diagram (paste into https://mermaid.live)
print(graph.get_graph().draw_mermaid())

# TRY THIS: add a third node "count" that stores len(greeting) in a new
# state key "length", and wire it between "shout" and END.
