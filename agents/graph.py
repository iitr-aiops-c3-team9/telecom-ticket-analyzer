"""LangGraph workflow (TASK-09). Agents are stubs; TASK-10/11/12/14 replace them one by one.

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
from agents.schemas import (
    ApprovalDecision, Category, Citation, ClassificationResult, ResolutionSuggestion,
    RetrievedChunk, Route, Severity, SeverityResult, Ticket, TicketState, route,
)

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "checkpoints.sqlite"


# ---- Stub agents: fixed sample outputs. Each returns only the field it owns. ----
def classify(state: TicketState) -> dict:  # TASK-10
    return {"classification": ClassificationResult(category=Category.NETWORK, confidence=0.9, rationale="stub")}


def severity(state: TicketState) -> dict:  # TASK-11
    return {"severity": SeverityResult(severity=Severity.P3, confidence=0.9, rationale="stub")}


def retrieve(state: TicketState) -> dict:  # TASK-08
    return {"retrieved": [RetrievedChunk(source="stub.pdf", page=1, text="Restart the device.", score=1.0)]}


def router(state: TicketState) -> dict:  # TASK-13 adds logging; the rule itself is final
    return {"route": route(state)}


def resolution(state: TicketState) -> dict:  # TASK-12
    cites = [Citation(source=c.source, page=c.page) for c in state.retrieved] or [Citation(source="stub.pdf", page=1)]
    return {"resolution": ResolutionSuggestion(steps=["Restart the device."], citations=cites, confidence=0.8)}


def triage(state: TicketState) -> dict:  # human writes the steps at approval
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
    for name, fn in [("classify", classify), ("severity", severity), ("retrieve", retrieve), ("router", router),
                     ("resolution", resolution), ("triage", triage), ("approval", approval)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "severity")
    g.add_edge("classify", "retrieve")
    g.add_edge(["severity", "retrieve"], "router")  # waits for both parallel branches
    g.add_conditional_edges("router", lambda s: s.route.value, {
        Route.URGENT.value: "resolution",
        Route.STANDARD.value: "resolution",
        Route.HUMAN_TRIAGE.value: "triage",
    })
    g.add_edge("resolution", "approval")
    g.add_edge("triage", "approval")
    g.add_edge("approval", END)
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(db_path: Path | str = DEFAULT_DB) -> SqliteSaver:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    # Streamlit reruns scripts on other threads, so the connection must be shareable.
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=_SCHEMA_TYPES))


# Checkpoints may only rebuild our own schema types (LangGraph blocks unknown types).
_SCHEMA_TYPES = [(schemas.__name__, name) for name, obj in vars(schemas).items()
                 if inspect.isclass(obj) and issubclass(obj, (BaseModel, Enum)) and obj.__module__ == schemas.__name__]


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
