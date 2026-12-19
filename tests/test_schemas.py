import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.graph import CLASSIFY, RETRIEVE, ROUTER, SEVERITY
from agents.schemas import (
    ApprovalDecision,
    ClassificationResult,
    ResolutionSuggestion,
    Route,
    Severity,
    Ticket,
    TicketState,
    route,
)
from tests.helpers import assessed, classified


def state(cat_conf=0.9, sev=Severity.P3, sev_conf=0.9):
    return TicketState(ticket=Ticket(ticket_id="T1", text="No signal"),
                       classification=classified(confidence=cat_conf), severity=assessed(sev, sev_conf))


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"sev": Severity.P1}, Route.URGENT),
    ({"sev": Severity.P2}, Route.URGENT),
    ({"sev": Severity.P3}, Route.STANDARD),
    ({"sev": Severity.P4}, Route.STANDARD),
    ({"sev": Severity.P1, "cat_conf": 0.59}, Route.HUMAN_TRIAGE),
    ({"sev_conf": 0.2}, Route.HUMAN_TRIAGE),
    ({"cat_conf": 0.6, "sev_conf": 0.6}, Route.STANDARD),  # threshold is inclusive
])
def test_router(kwargs, expected):
    assert route(state(**kwargs)) == expected


def test_router_missing_outputs_goes_to_triage():
    assert route(TicketState(ticket=Ticket(ticket_id="T1", text="x"))) == Route.HUMAN_TRIAGE


def test_validation():
    with pytest.raises(ValidationError):
        ClassificationResult(summary="stub summary", category="network", confidence=1.5, rationale="x")
    with pytest.raises(ValidationError):
        Ticket(ticket_id="T1", text="   ")  # blank text never reaches an agent
    with pytest.raises(ValidationError):
        ResolutionSuggestion(steps=["reboot"], citations=[], confidence=0.8)


def test_parallel_branches_work_with_state():
    """Severity and retrieval write in the same step; errors from both must be kept."""
    g = StateGraph(TicketState)
    g.add_node(CLASSIFY, lambda _: {"classification": classified()})
    g.add_node(SEVERITY, lambda _: {"severity": assessed(), "errors": ["sev warn"]})
    g.add_node(RETRIEVE, lambda _: {"retrieved": [], "errors": ["ret warn"]})
    g.add_node(ROUTER, lambda s: {"route": route(s)})
    g.add_edge(START, CLASSIFY)
    g.add_edge(CLASSIFY, SEVERITY)
    g.add_edge(CLASSIFY, RETRIEVE)
    g.add_edge([SEVERITY, RETRIEVE], ROUTER)
    g.add_edge(ROUTER, END)
    out = g.compile().invoke(TicketState(ticket=Ticket(ticket_id="T1", text="x")))
    assert out["route"] == Route.STANDARD
    assert sorted(out["errors"]) == ["ret warn", "sev warn"]


def test_naive_created_at_is_local_time_and_comparable():
    naive = Ticket(ticket_id="T1", text="x", created_at="2026-11-01T07:30:00")
    aware = Ticket(ticket_id="T2", text="x", created_at="2026-11-01T02:00:00+00:00")
    assert str(naive.created_at.tzinfo) == "Asia/Kolkata"
    assert naive.created_at == aware.created_at  # 07:30 IST == 02:00 UTC; mixing them no longer raises


def test_edited_decision_needs_steps():
    with pytest.raises(ValidationError, match="edited_steps"):
        ApprovalDecision(status="edited", reviewer="r")
    assert ApprovalDecision(status="edited", reviewer="r", edited_steps=["Reboot"]).edited_steps == ["Reboot"]
