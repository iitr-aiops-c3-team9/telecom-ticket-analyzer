"""LangGraph workflow (TASK-09). Stub agents are replaced one by one (done: TASK-10, TASK-11).

Flow: classify -> (severity || retrieve) -> router -> resolution | triage -> approval (interrupt) -> END
Print the diagram: python -m agents.graph
"""
import inspect
import sqlite3
from enum import Enum
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from agents import schemas
from agents.classification import classify
from agents.dataset import DATA_DIR
from agents.schemas import (
    ApprovalDecision,
    Citation,
    ResolutionSuggestion,
    RetrievedChunk,
    Route,
    Ticket,
    TicketState,
    route,
)
from agents.severity import severity

DEFAULT_DB = DATA_DIR / "checkpoints.sqlite"
STUB_SOURCE = "stub.pdf"
STUB_STEP = "Restart the device."
CLASSIFY, SEVERITY, RETRIEVE, ROUTER = "classify", "severity", "retrieve", "router"
RESOLUTION, TRIAGE, APPROVAL = "resolution", "triage", "approval"

# Checkpoints may only rebuild our own schema types (LangGraph blocks unknown types).
_SCHEMA_TYPES = [(schemas.__name__, name) for name, obj in vars(schemas).items()
                 if inspect.isclass(obj) and issubclass(obj, (BaseModel, Enum)) and obj.__module__ == schemas.__name__]


# ---- Agents. Real: classify (TASK-10), severity (TASK-11). Stubs with fixed outputs: the rest. ----
def retrieve(_state: TicketState) -> dict:  # TASK-08
    return {"retrieved": [RetrievedChunk(source=STUB_SOURCE, page=1, text=STUB_STEP, score=1.0)]}


def router(state: TicketState) -> dict:  # TASK-13 adds logging; the rule itself is final
    return {"route": route(state)}


def resolution(state: TicketState) -> dict:  # TASK-12
    cites = [Citation(source=c.source, page=c.page) for c in state.retrieved] or [Citation(source=STUB_SOURCE, page=1)]
    return {"resolution": ResolutionSuggestion(steps=[STUB_STEP], citations=cites, confidence=0.8)}


def triage(_state: TicketState) -> dict:  # human writes the steps at approval
    return {}


def approval(state: TicketState) -> dict:  # TASK-14
    # Pauses the run; the inbox resumes it with Command(resume=<ApprovalDecision dict>).
    decision = interrupt({
        "ticket_id": state.ticket.ticket_id,
        "route": state.route.value if state.route else None,
        "resolution": state.resolution.model_dump() if state.resolution else None,
    })
    return {"approval": ApprovalDecision.model_validate(decision)}  # validate reviewer input


def build_graph(checkpointer=None):
    g = StateGraph(TicketState)
    nodes = {CLASSIFY: classify, SEVERITY: severity, RETRIEVE: retrieve, ROUTER: router,
             RESOLUTION: resolution, TRIAGE: triage, APPROVAL: approval}
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, CLASSIFY)
    g.add_edge(CLASSIFY, SEVERITY)
    g.add_edge(CLASSIFY, RETRIEVE)
    g.add_edge([SEVERITY, RETRIEVE], ROUTER)  # waits for both parallel branches
    g.add_conditional_edges(ROUTER, lambda s: s.route.value, {
        Route.URGENT.value: RESOLUTION,
        Route.STANDARD.value: RESOLUTION,
        Route.HUMAN_TRIAGE.value: TRIAGE,
    })
    g.add_edge(RESOLUTION, APPROVAL)
    g.add_edge(TRIAGE, APPROVAL)
    g.add_edge(APPROVAL, END)
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(db_path: Path | str = DEFAULT_DB) -> SqliteSaver:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    # Streamlit reruns scripts on other threads, so the connection must be shareable.
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=_SCHEMA_TYPES))



def _config(ticket_id: str) -> dict:
    return {"configurable": {"thread_id": ticket_id}}


def get_ticket_state(graph, ticket_id: str) -> TicketState:
    return TicketState.model_validate(graph.get_state(_config(ticket_id)).values)


def run_ticket(graph, ticket: Ticket) -> TicketState:
    """Run a new ticket until it pauses for human approval. Returns the saved state."""
    graph.invoke(TicketState(ticket=ticket), _config(ticket.ticket_id))
    return get_ticket_state(graph, ticket.ticket_id)


def resume_ticket(graph, ticket_id: str, decision: dict) -> TicketState:
    """Resume a paused ticket with the reviewer's decision. Returns the final state."""
    graph.invoke(Command(resume=decision), _config(ticket_id))
    return get_ticket_state(graph, ticket_id)


def is_paused(graph, ticket_id: str) -> bool:
    return bool(graph.get_state(_config(ticket_id)).next)


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
