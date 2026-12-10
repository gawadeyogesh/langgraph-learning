"""
LESSON 10 — Serve your agent as a web API (FastAPI)
====================================================
A graph in a script is only useful to you. A graph behind an HTTP API can be
used by a website, a mobile app, another service, or a teammate.

We take lesson 8's streaming chat agent (imported, not copied) and expose:

  GET  /                       a tiny chat web page (open it in a browser!)
  POST /chat                   {"thread_id", "message"} -> full reply as JSON
  POST /chat/stream            same input -> reply streamed word by word (SSE)
  GET  /history/{thread_id}    the saved conversation of one thread
  GET  /docs                   auto-generated, clickable API docs (FastAPI)

Key ideas:
  * thread_id comes from the CLIENT, so every user/browser tab gets its own
    memory (the checkpointer from lesson 3, keyed by thread_id).
  * Streaming over HTTP uses Server-Sent Events (SSE): the server keeps the
    response open and sends lines like  data: {"type":"token","text":"Hi"}
    as they happen. Browsers read them with fetch() + a stream reader.
  * The graph is built ONCE at startup and shared by all requests.

Setup (already done in .venv):  pip install fastapi uvicorn
Run:   .venv/Scripts/python 10_web_api.py
Then open  http://127.0.0.1:8000        (chat page)
      or   http://127.0.0.1:8000/docs   (try the API by clicking)
Stop with Ctrl+C.
"""
import importlib
import json

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

# Reuse lesson 8's compiled graph. (A file name starting with a digit can't be
# imported with a normal `import`, so we use importlib.)
lesson8 = importlib.import_module("08_streaming_tokens")
graph = lesson8.graph

app = FastAPI(title="LangGraph Chat API", description=f"Model mode: {lesson8.MODE}")


class ChatRequest(BaseModel):
    thread_id: str = "web-1"
    message: str


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def text_of(message: dict) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if b["type"] == "text")


# ------------------------------------------------------------- endpoints ----
@app.post("/chat")
def chat(req: ChatRequest):
    """Wait for the whole answer, return it as JSON. Simplest for other apps."""
    state = graph.invoke({"messages": [{"role": "user", "content": req.message}]},
                         config_for(req.thread_id))
    if state.get("last_stop") == "refusal":
        return {"thread_id": req.thread_id, "reply": None, "refused": True}
    return {"thread_id": req.thread_id, "reply": text_of(state["messages"][-1])}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Stream the answer as Server-Sent Events while the graph is running."""
    def events():
        inputs = {"messages": [{"role": "user", "content": req.message}]}
        try:
            for event in graph.stream(inputs, config_for(req.thread_id), stream_mode="custom"):
                yield f"data: {json.dumps(event)}\n\n"   # token / status events
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:  # tell the client instead of silently dying
            yield f"data: {json.dumps({'type': 'error', 'text': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/history/{thread_id}")
def history(thread_id: str):
    """Show what the checkpointer remembers for this thread."""
    values = graph.get_state(config_for(thread_id)).values
    return [{"role": m["role"], "text": text_of(m)}
            for m in values.get("messages", []) if text_of(m)]


# ------------------------------------------------------------- web page -----
PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LangGraph Chat</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 24px auto; padding: 0 16px; }
  #log { border: 1px solid #ccc; border-radius: 8px; padding: 12px; height: 380px; overflow-y: auto; }
  .you { color: #1a56db; margin: 8px 0 2px; } .bot { margin: 2px 0 10px; white-space: pre-wrap; }
  .status { color: #888; font-size: 0.9em; }
  form { display: flex; gap: 8px; margin-top: 12px; }
  input { flex: 1; padding: 8px; } button { padding: 8px 16px; }
</style></head>
<body>
<h2>LangGraph Chat</h2>
<p class="status">Mode: __MODE__ &middot; each browser tab has its own memory</p>
<div id="log"></div>
<form id="f"><input id="msg" placeholder="Try: what's the weather in Mumbai?" autocomplete="off">
<button>Send</button></form>
<script>
const threadId = "tab-" + Math.random().toString(36).slice(2, 8);
const log = document.getElementById("log");

document.getElementById("f").onsubmit = async (e) => {
  e.preventDefault();
  const input = document.getElementById("msg");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  log.insertAdjacentHTML("beforeend", `<div class="you"></div><div class="bot"></div>`);
  log.lastElementChild.previousElementSibling.textContent = "You: " + message;
  const bot = log.lastElementChild;
  bot.textContent = "Bot: ";

  const res = await fetch("/chat/stream", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({thread_id: threadId, message}),
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, {stream: true});
    const parts = buffer.split("\\n\\n");     // SSE events end with a blank line
    buffer = parts.pop();
    for (const part of parts) {
      if (!part.startsWith("data: ")) continue;
      const ev = JSON.parse(part.slice(6));
      if (ev.type === "token") bot.textContent += ev.text;
      else if (ev.type === "status" || ev.type === "error") {
        const s = document.createElement("div");
        s.className = "status"; s.textContent = "... " + ev.text;
        bot.appendChild(s);
      }
      log.scrollTop = log.scrollHeight;
    }
  }
};
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.replace("__MODE__", lesson8.MODE)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

# TRY THIS:
#  1. Open two browser tabs and chat in both: they don't share memory.
#  2. Call the API from PowerShell:
#     Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
#       -ContentType "application/json" -Body '{"thread_id":"ps","message":"weather in Delhi?"}'
#  3. Swap lesson 8's InMemorySaver for SqliteSaver (lesson 7) so chats
#     survive a server restart.
