"""
LESSON 3 — Memory with a checkpointer (threads)
================================================
By default a graph forgets everything after invoke() returns.
A CHECKPOINTER saves the state after every step, keyed by a "thread_id".
Call the graph again with the same thread_id -> it continues from where it left.

This is how chatbots remember a conversation.

Also introduced: the built-in `add_messages` reducer and MessagesState,
the standard way to hold a chat history.

Run:  .venv/Scripts/python 03_memory_checkpointer.py
"""
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver


# A fake "bot" so you don't need an API key yet.
def bot(state: MessagesState) -> dict:
    user_msgs = [m for m in state["messages"] if m.type == "human"]
    last = user_msgs[-1].content
    reply = f"You said '{last}'. That's message #{len(user_msgs)} from you."
    if last.lower().startswith("my name is"):
        reply = f"Nice to meet you, {last[11:]}!"
    if "my name" in last.lower() and "?" in last:
        names = [m.content[11:] for m in user_msgs if m.content.lower().startswith("my name is")]
        reply = f"Your name is {names[-1]}." if names else "You never told me!"
    return {"messages": [AIMessage(reply)]}


builder = StateGraph(MessagesState)
builder.add_node("bot", bot)
builder.add_edge(START, "bot")
builder.add_edge("bot", END)

graph = builder.compile(checkpointer=InMemorySaver())  # <-- memory!


def chat(text: str, thread: str):
    config = {"configurable": {"thread_id": thread}}
    out = graph.invoke({"messages": [("user", text)]}, config)
    print(f"[{thread}] user: {text}\n[{thread}] bot : {out['messages'][-1].content}")


chat("My name is Ajinkya", thread="A")
chat("How are you?", thread="A")
chat("What is my name?", thread="A")   # remembers — same thread
chat("What is my name?", thread="B")   # new thread = fresh memory

# You can inspect the saved state of any thread:
snapshot = graph.get_state({"configurable": {"thread_id": "A"}})
print("\nThread A has", len(snapshot.values["messages"]), "messages saved.")
