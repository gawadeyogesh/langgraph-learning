"""
LESSON 7 — Permanent memory (SQLite) and time travel
=====================================================
In lesson 3, InMemorySaver forgot everything when the program stopped.
Here we fix that and then use the saved history to "travel in time".

PART A  SqliteSaver
        Saves every checkpoint into a file (memory.db). Run this script
        several times: the visit counter keeps growing between runs.

PART B  Time travel  (works with any checkpointer)
        Because LangGraph saves the state after EVERY step, you can:
          * get_state_history(config)   -> list every saved step
          * invoke(None, old_config)    -> REPLAY from an earlier step
          * update_state(old_config, x) -> FORK: change the past, then
                                           continue on a new branch
        Great for debugging ("what was the state before it went wrong?")
        and for "undo / try a different choice" features.

Setup (already done in .venv):  pip install langgraph-checkpoint-sqlite
Run:  .venv/Scripts/python 07_persistence_time_travel.py   (run it twice!)
"""
import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END


# =========================================================== PART A ====
class VisitState(TypedDict):
    visits: Annotated[list[str], operator.add]


def log_visit(state: VisitState) -> dict:
    return {"visits": [f"visit #{len(state.get('visits', [])) + 1}"]}


visit_builder = StateGraph(VisitState)
visit_builder.add_node("log_visit", log_visit)
visit_builder.add_edge(START, "log_visit")
visit_builder.add_edge("log_visit", END)


# =========================================================== PART B ====
HOTEL_RATE = {"Pune": 3000, "Goa": 5000, "Manali": 4000}  # Rs per night


class TripState(TypedDict):
    city: str
    nights: int
    hotel_rate: int
    budget: int
    booking: str


def pick_hotel(state: TripState) -> dict:
    return {"hotel_rate": HOTEL_RATE.get(state["city"], 3500)}


def plan_budget(state: TripState) -> dict:
    return {"budget": state["hotel_rate"] * state["nights"]}


def book(state: TripState) -> dict:
    return {"booking": f"Booked {state['nights']} nights in {state['city']} "
                       f"for Rs {state['budget']}"}


trip_builder = StateGraph(TripState)
trip_builder.add_node("pick_hotel", pick_hotel)
trip_builder.add_node("plan_budget", plan_budget)
trip_builder.add_node("book", book)
trip_builder.add_edge(START, "pick_hotel")
trip_builder.add_edge("pick_hotel", "plan_budget")
trip_builder.add_edge("plan_budget", "book")
trip_builder.add_edge("book", END)


if __name__ == "__main__":
    # One SQLite file holds the checkpoints of BOTH graphs (different threads).
    with SqliteSaver.from_conn_string("memory.db") as saver:

        # ---------------- PART A: memory that survives restarts --------
        print("=== PART A: permanent memory ===")
        visits = visit_builder.compile(checkpointer=saver)
        cfg = {"configurable": {"thread_id": "visitor-1"}}
        out = visits.invoke({}, cfg)
        print(f"This script has run {len(out['visits'])} time(s): {out['visits']}")
        print("(Run the script again and this number goes up.)\n")

        # ---------------- PART B: time travel --------------------------
        print("=== PART B: time travel ===")
        trip = trip_builder.compile(checkpointer=saver)
        cfg = {"configurable": {"thread_id": "trip-1"}}
        # Delete this thread's old history so each run starts clean.
        saver.delete_thread("trip-1")

        result = trip.invoke({"city": "Pune", "nights": 3}, cfg)
        print("Original run :", result["booking"])

        # 1) Look at every saved step (newest first)
        print("\nSaved history (newest first):")
        history = list(trip.get_state_history(cfg))
        for snap in history:
            print(f"  step {snap.metadata['step']:>2} | next={snap.next} | "
                  f"budget={snap.values.get('budget')}")

        # Find the checkpoint saved just BEFORE "plan_budget" ran
        before_budget = next(s for s in history if s.next == ("plan_budget",))

        # 2) REPLAY: continue from that old point with the same state
        replay = trip.invoke(None, before_budget.config)
        print("\nReplay       :", replay["booking"])

        # 3) FORK: change the past (5 nights instead of 3), then continue.
        #    The original history is kept; this creates a new branch.
        forked_cfg = trip.update_state(before_budget.config, {"nights": 5})
        fork = trip.invoke(None, forked_cfg)
        print("Fork (5 nts) :", fork["booking"])

        # The thread's "current" state is now the end of the fork
        print("\nCurrent state of trip-1:", trip.get_state(cfg).values["booking"])

# TRY THIS:
#  1. Fork from the checkpoint before "pick_hotel" and change the city to
#     "Goa". Notice the hotel rate AND the budget are recomputed.
#  2. Open memory.db with any SQLite viewer (e.g. "DB Browser for SQLite")
#     and look at the checkpoints table.
#  3. Add SqliteSaver to lesson 5's agent so it remembers past questions.
