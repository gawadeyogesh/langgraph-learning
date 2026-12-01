"""
LESSON 4 — Human-in-the-loop with interrupt()
==============================================
Sometimes an agent must PAUSE and ask a human (e.g. "approve this payment?").

  * interrupt(payload)   inside a node pauses the graph and hands `payload` out.
  * Command(resume=val)  continues the paused graph; interrupt() returns `val`.

Requires a checkpointer (the paused state must be saved somewhere).

Run:  .venv/Scripts/python 04_human_in_the_loop.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


class State(TypedDict):
    action: str
    approved: bool
    result: str


def plan(state: State) -> dict:
    return {"action": "Send $500 to vendor"}


def ask_human(state: State) -> dict:
    answer = interrupt({"question": f"Approve '{state['action']}'? (yes/no)"})
    return {"approved": answer.strip().lower() == "yes"}


def execute(state: State) -> dict:
    if state["approved"]:
        return {"result": f"DONE: {state['action']}"}
    return {"result": "Cancelled by human."}


builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("ask_human", ask_human)
builder.add_node("execute", execute)
builder.add_edge(START, "plan")
builder.add_edge("plan", "ask_human")
builder.add_edge("ask_human", "execute")
builder.add_edge("execute", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "pay-1"}}

# First run — stops at the interrupt
out = graph.invoke({}, config)
question = out["__interrupt__"][0].value["question"]
print("Graph paused. It asks:", question)

# Get a real answer from you in the terminal, then resume
answer = input("> ")
final = graph.invoke(Command(resume=answer), config)
print(final["result"])
