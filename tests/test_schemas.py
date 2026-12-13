import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.schemas import (
    Category, ClassificationResult, ResolutionSuggestion, Route, Severity,
    SeverityResult, Ticket, TicketState, route,
)


def state(cat_conf=0.9, sev=Severity.P3, sev_conf=0.9):
    return TicketState(
        ticket=Ticket(ticket_id="T1", text="No signal"),
        classification=ClassificationResult(summary="stub summary", category=Category.NETWORK, confidence=cat_conf, rationale="x"),
        severity=SeverityResult(severity=sev, confidence=sev_conf, rationale="x"),
    )


@pytest.mark.parametrize("kwargs,expected", [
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
        ResolutionSuggestion(steps=["reboot"], citations=[], confidence=0.8)


def test_parallel_branches_work_with_state():
    """Severity and retrieval write in the same step; errors from both must be kept."""
    g = StateGraph(TicketState)
    g.add_node("classify", lambda s: {"classification": state().classification})
    g.add_node("severity", lambda s: {"severity": state().severity, "errors": ["sev warn"]})
    g.add_node("retrieve", lambda s: {"retrieved": [], "errors": ["ret warn"]})
    g.add_node("router", lambda s: {"route": route(s)})
    g.add_edge(START, "classify")
    g.add_edge("classify", "severity")
    g.add_edge("classify", "retrieve")
    g.add_edge(["severity", "retrieve"], "router")
    g.add_edge("router", END)
    out = g.compile().invoke(TicketState(ticket=Ticket(ticket_id="T1", text="x")))
    assert out["route"] == Route.STANDARD
    assert sorted(out["errors"]) == ["ret warn", "sev warn"]
