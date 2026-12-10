"""
LESSON 8 — Streaming tokens: replies that appear word by word
==============================================================
So far, invoke() waited until the whole graph was done. Real chat apps show
the answer AS IT IS WRITTEN. LangGraph supports several stream modes:

  stream_mode="values"   full state after every step          (lesson 7)
  stream_mode="updates"  what each node changed               (lesson 2)
  stream_mode="custom"   ANY data a node sends while running  <- new!

Inside a node, get_stream_writer() gives you a function `writer(...)`.
Everything you pass to it comes out of graph.stream() immediately, while
the node is still running. We send two kinds of events:
  {"type": "token",  "text": "..."}   a piece of Claude's answer
  {"type": "status", "text": "..."}   progress, e.g. "calling get_weather"

You can ask for several modes at once: stream_mode=["custom", "updates"].

This is lesson 5's agent + lesson 3's memory, now streaming, in a chat loop.
With $env:ANTHROPIC_API_KEY set it streams real Claude, otherwise DEMO mode
fakes the streaming so you can still see it.

Run:  .venv/Scripts/python 08_streaming_tokens.py     (type 'quit' to exit)
"""
import operator
import os
import sys
import time
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import StateGraph, START, END

MODEL = "claude-opus-5-5"
SYSTEM = "You are a friendly, concise assistant. Use tools when they help."


# ================================================================ tool ====
def get_weather(city: str) -> str:
    fake = {"pune": "31 C, sunny", "mumbai": "29 C, humid", "delhi": "18 C, hazy"}
    return fake.get(city.lower(), f"No weather data for {city}.")


TOOLS = [{
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                     "required": ["city"], "additionalProperties": False},
    "strict": True,
}]


# =============================================================== model ====
# stream_llm(messages, on_text) calls on_text(piece) for every piece of text
# as it arrives, then returns (stop_reason, content_blocks_as_dicts).
if os.environ.get("ANTHROPIC_API_KEY"):
    import anthropic
    client = anthropic.Anthropic()
    MODE = "REAL Claude"

    def stream_llm(messages, on_text):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS,
            messages=messages,
            output_config={"effort": "low"},  # chat: quick replies
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        ) as stream:
            for text in stream.text_stream:   # <- arrives piece by piece
                on_text(text)
            final = stream.get_final_message()
        return final.stop_reason, [b.model_dump(exclude_none=True) for b in final.content]
else:
    MODE = "DEMO (fake streaming, no API key)"

    def stream_llm(messages, on_text):
        def say(sentence):
            for word in sentence.split(" "):
                on_text(word + " ")
                time.sleep(0.08)  # pretend the model is "typing"
            return [{"type": "text", "text": sentence}]

        last = messages[-1]["content"]
        if isinstance(last, list):  # tool results came back -> final answer
            return "end_turn", say(f"Right now it is {last[0]['content']} there. "
                                   "Enjoy your day!")
        if "weather" in last.lower():
            city = next((c for c in ["Pune", "Mumbai", "Delhi"] if c.lower() in last.lower()), "Pune")
            blocks = say("Sure, let me check that for you.")
            blocks.append({"type": "tool_use", "id": f"t{len(messages)}",
                           "name": "get_weather", "input": {"city": city}})
            return "tool_use", blocks
        return "end_turn", say(f"You said: '{last}'. I'm the demo bot - ask me about "
                               "the weather in Pune, Mumbai or Delhi!")


# =============================================================== graph ====
class State(TypedDict):
    messages: Annotated[list, operator.add]
    last_stop: str


def agent(state: State) -> dict:
    writer = get_stream_writer()
    stop, content = stream_llm(
        state["messages"],
        on_text=lambda piece: writer({"type": "token", "text": piece}),
    )
    if stop == "refusal":
        writer({"type": "status", "text": "Claude declined to answer this."})
        return {"last_stop": stop}
    return {"messages": [{"role": "assistant", "content": content}], "last_stop": stop}


def tools(state: State) -> dict:
    writer = get_stream_writer()
    results = []
    for b in state["messages"][-1]["content"]:
        if b["type"] != "tool_use":
            continue
        writer({"type": "status", "text": f"calling {b['name']}({b['input']})"})
        results.append({"type": "tool_result", "tool_use_id": b["id"],
                        "content": get_weather(**b["input"])})
    return {"messages": [{"role": "user", "content": results}]}


def route(state: State) -> Literal["tools", "__end__"]:
    return "tools" if state["last_stop"] == "tool_use" else END


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route)
builder.add_edge("tools", "agent")
graph = builder.compile(checkpointer=InMemorySaver())  # remembers the chat


# ================================================================ chat ====
def chat_turn(text: str, config: dict):
    print("Bot: ", end="", flush=True)
    inputs = {"messages": [{"role": "user", "content": text}]}
    for mode, data in graph.stream(inputs, config, stream_mode=["custom", "updates"]):
        if mode == "custom" and data["type"] == "token":
            print(data["text"], end="", flush=True)        # word by word
        elif mode == "custom" and data["type"] == "status":
            print(f"\n     ... {data['text']}\n     ", end="", flush=True)
        # mode == "updates" fires when a node FINISHES; we don't need it to
        # print, but it is useful for logging: print(data) to see it.
    print("\n")


if __name__ == "__main__":
    print(f"Mode: {MODE}\nType a message (or 'quit').\n")
    config = {"configurable": {"thread_id": "chat-1"}}
    while True:
        try:
            text = input("You: ").strip()
        except EOFError:
            break
        if not sys.stdin.isatty():
            print(text)  # echo piped input so the transcript reads well
        if text.lower() in {"quit", "exit", ""}:
            break
        chat_turn(text, config)

# TRY THIS:
#  1. Print the "updates" events too and watch when each node finishes.
#  2. Add a "status" event in agent() saying "thinking..." before the call.
#  3. Real Claude only: change effort to "high" and notice the longer pause
#     before the first token (Claude thinks first, then writes).
