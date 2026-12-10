"""
LESSON 9 — Parallel branches: run nodes at the same time, then merge
=====================================================================
If three steps don't depend on each other, why wait for them one by one?

PART A  Fan-out / fan-in (a fixed number of branches)
                         +-> weather -+
          START -> plan -+-> hotels  -+-> summary -> END
                         +-> events  -+
        * FAN-OUT: give one node several outgoing edges -> they all run
          in the SAME step, in parallel.
        * FAN-IN:  add_edge([a, b, c], "summary") -> summary waits for ALL.
        * If parallel nodes write the SAME key you MUST give it a reducer
          (e.g. operator.add), or LangGraph raises InvalidUpdateError
          because it can't know which value wins.

PART B  Send(): a dynamic number of branches (map-reduce)
        You don't always know how many branches you need (one per city,
        per document, per search result...). A routing function can return
        [Send("node", payload), ...] -> one parallel copy of the node per
        item, each with its OWN small input. Results merge via the reducer.

Each node sleeps 1 second to fake slow work (an API call). Watch the
timings: 3 nodes x 1s finish in ~1s, not 3s.

Run:  .venv/Scripts/python 09_parallel_branches.py
"""
import operator
import time
from typing import Annotated, TypedDict

from langgraph.errors import InvalidUpdateError
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

T0 = time.perf_counter()


def log(msg: str):
    print(f"  [{time.perf_counter() - T0:4.1f}s] {msg}")


# =========================================================== PART A ====
class TripState(TypedDict):
    city: str
    findings: Annotated[list[str], operator.add]  # reducer: merge parallel writes
    summary: str


def plan(state: TripState) -> dict:
    log(f"plan: researching {state['city']}")
    return {}


def weather(state: TripState) -> dict:
    log("weather: start"); time.sleep(1); log("weather: done")
    return {"findings": ["Weather: 31 C, sunny"]}


def hotels(state: TripState) -> dict:
    log("hotels: start"); time.sleep(1); log("hotels: done")
    return {"findings": ["Hotels: 3 under Rs 3000/night"]}


def events(state: TripState) -> dict:
    log("events: start"); time.sleep(1); log("events: done")
    return {"findings": ["Events: Sawai music festival this weekend"]}


def summary(state: TripState) -> dict:
    log(f"summary: merging {len(state['findings'])} findings")
    return {"summary": " | ".join(sorted(state["findings"]))}


a = StateGraph(TripState)
for name, fn in [("plan", plan), ("weather", weather), ("hotels", hotels),
                 ("events", events), ("summary", summary)]:
    a.add_node(name, fn)
a.add_edge(START, "plan")
for branch in ["weather", "hotels", "events"]:
    a.add_edge("plan", branch)                          # fan-out
a.add_edge(["weather", "hotels", "events"], "summary")  # fan-in: wait for all 3
a.add_edge("summary", END)
trip_graph = a.compile()


# ---- What happens WITHOUT a reducer? --------------------------------
class NoReducerState(TypedDict):
    city: str
    findings: list[str]  # no reducer!


def weather_v2(state: NoReducerState) -> dict:
    return {"findings": ["Weather: 31 C, sunny"]}


def hotels_v2(state: NoReducerState) -> dict:
    return {"findings": ["Hotels: 3 under Rs 3000/night"]}


broken = StateGraph(NoReducerState)
broken.add_node("weather", weather_v2)
broken.add_node("hotels", hotels_v2)
broken.add_edge(START, "weather")
broken.add_edge(START, "hotels")
broken.add_edge("weather", END)
broken.add_edge("hotels", END)
broken_graph = broken.compile()


# =========================================================== PART B ====
class CompareState(TypedDict):
    cities: list[str]
    scores: Annotated[list[tuple[str, int]], operator.add]
    best: str


class CityTask(TypedDict):  # the small private input each parallel copy gets
    city: str


SCORES = {"Pune": 8, "Goa": 9, "Manali": 7, "Mumbai": 6, "Jaipur": 8}


def fan_out_cities(state: CompareState) -> list[Send]:
    # One Send per city -> as many parallel "rate_city" runs as cities
    return [Send("rate_city", {"city": c}) for c in state["cities"]]


def rate_city(task: CityTask) -> dict:
    log(f"rate_city({task['city']}): start")
    time.sleep(1)
    return {"scores": [(task["city"], SCORES.get(task["city"], 5))]}


def pick_best(state: CompareState) -> dict:
    best = max(state["scores"], key=lambda s: s[1])
    log(f"pick_best: {len(state['scores'])} scores in, winner {best[0]}")
    return {"best": f"{best[0]} (score {best[1]})"}


b = StateGraph(CompareState)
b.add_node("rate_city", rate_city)
b.add_node("pick_best", pick_best)
b.add_conditional_edges(START, fan_out_cities, ["rate_city"])
b.add_edge("rate_city", "pick_best")
b.add_edge("pick_best", END)
compare_graph = b.compile()


# ================================================================ run ====
if __name__ == "__main__":
    print("=== PART A: fan-out / fan-in ===")
    T0 = time.perf_counter()
    out = trip_graph.invoke({"city": "Pune", "findings": []})
    print("Summary:", out["summary"])
    print(f"Total: {time.perf_counter() - T0:.1f}s for 3 one-second tasks\n")

    print("=== Same key, NO reducer ===")
    T0 = time.perf_counter()
    try:
        broken_graph.invoke({"city": "Pune", "findings": []})
    except InvalidUpdateError as e:
        print("InvalidUpdateError:", str(e).splitlines()[0], "\n")

    print("=== PART B: Send() map-reduce over 5 cities ===")
    T0 = time.perf_counter()
    out = compare_graph.invoke({"cities": ["Pune", "Goa", "Manali", "Mumbai", "Jaipur"],
                                "scores": []})
    print("Scores:", out["scores"])
    print("Best  :", out["best"])
    print(f"Total: {time.perf_counter() - T0:.1f}s for 5 one-second tasks")

    print("\n--- Part A graph (paste into https://mermaid.live) ---")
    print(trip_graph.get_graph().draw_mermaid())

# TRY THIS:
#  1. Add a 4th branch "food" to Part A. Remember the fan-in list!
#  2. Make "hotels" sleep 3 seconds. Does summary wait for it? (It must.)
#  3. In Part B, give each rate_city an LLM call (lesson 5) to score
#     cities for real - this is how "research N things in parallel" agents work.
