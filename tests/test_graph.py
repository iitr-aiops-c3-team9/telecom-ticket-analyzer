from agents import graph as G
from agents.schemas import Route, Severity, SeverityResult, Ticket

DECISION = {"status": "approved", "reviewer": "tester"}


def test_run_pause_resume_and_persist(tmp_path):
    db = tmp_path / "cp.sqlite"
    g = G.build_graph(G.open_checkpointer(db))
    state = G.run_ticket(g, Ticket(ticket_id="T1", text="No signal"))

    assert state.route == Route.STANDARD
    assert state.resolution.citations[0].source == "stub.pdf"
    assert state.approval is None and G.is_paused(g, "T1")

    # A fresh graph + connection (like an app restart) can resume the same thread.
    g2 = G.build_graph(G.open_checkpointer(db))
    assert G.is_paused(g2, "T1")
    final = G.resume_ticket(g2, "T1", DECISION)
    assert final.approval.status == "approved"
    assert not G.is_paused(g2, "T1")


def test_low_confidence_goes_to_triage(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "severity", lambda s: {
        "severity": SeverityResult(severity=Severity.P1, confidence=0.3, rationale="unsure")})
    g = G.build_graph(G.open_checkpointer(tmp_path / "cp.sqlite"))
    state = G.run_ticket(g, Ticket(ticket_id="T2", text="it's broken"))
    assert state.route == Route.HUMAN_TRIAGE
    assert state.resolution is None


def test_invalid_decision_rejected(tmp_path):
    g = G.build_graph(G.open_checkpointer(tmp_path / "cp.sqlite"))
    G.run_ticket(g, Ticket(ticket_id="T3", text="x"))
    try:
        G.resume_ticket(g, "T3", {"status": "maybe", "reviewer": "x"})
        raise AssertionError("expected validation error")
    except Exception as e:
        assert "status" in str(e)
    assert G.is_paused(g, "T3")  # bad input leaves the ticket waiting


def test_diagram_exports():
    mermaid = G.build_graph().get_graph().draw_mermaid()
    for node in ("classify", "severity", "retrieve", "router", "resolution", "triage", "approval"):
        assert node in mermaid
