import pytest
from pydantic import ValidationError

from agents import graph
from agents.schemas import Route, Severity, Ticket
from tests.helpers import assessed

DECISION = {"status": "approved", "reviewer": "tester"}
DB_NAME = "cp.sqlite"


def build(db):
    return graph.build_graph(graph.open_checkpointer(db))


def test_run_pause_resume_and_persist(tmp_path):
    db = tmp_path / DB_NAME
    g = build(db)
    state = graph.run_ticket(g, Ticket(ticket_id="T1", text="No signal"))

    assert state.route == Route.STANDARD
    assert state.resolution.citations[0].source == graph.STUB_SOURCE
    assert state.approval is None and graph.is_paused(g, "T1")

    # A fresh graph + connection (like an app restart) can resume the same thread.
    g2 = build(db)
    assert graph.is_paused(g2, "T1")
    final = graph.resume_ticket(g2, "T1", DECISION)
    assert final.approval.status == "approved"
    assert not graph.is_paused(g2, "T1")


def test_low_confidence_goes_to_triage(tmp_path, monkeypatch):
    monkeypatch.setattr(graph, "severity", lambda _: {"severity": assessed(Severity.P1, 0.3, "unsure")})
    state = graph.run_ticket(build(tmp_path / DB_NAME), Ticket(ticket_id="T2", text="it's broken"))
    assert state.route == Route.HUMAN_TRIAGE
    assert state.resolution is None


def test_invalid_decision_rejected(tmp_path):
    g = build(tmp_path / DB_NAME)
    graph.run_ticket(g, Ticket(ticket_id="T3", text="x"))
    with pytest.raises(ValidationError, match="status"):
        graph.resume_ticket(g, "T3", {"status": "maybe", "reviewer": "x"})
    assert graph.is_paused(g, "T3")  # bad input leaves the ticket waiting


def test_diagram_exports():
    mermaid = graph.build_graph().get_graph().draw_mermaid()
    for node in (graph.CLASSIFY, graph.SEVERITY, graph.RETRIEVE, graph.ROUTER, graph.RESOLUTION, graph.TRIAGE,
                 graph.APPROVAL):
        assert node in mermaid
