from datetime import datetime, timezone

import pandas as pd
import pytest

from agents import severity as S
from agents.schemas import Category, ClassificationResult, Route, Severity, SeverityResult, Ticket, TicketState, route
from tools.outage_logs import DATA_DIR, find_outage_events, outage_lookup

LOG = """timestamp,event_id,site_id,alarm_type,severity,message
2026-11-01T01:00:00,,S1,license_check,info,noise
2026-11-01T07:05:00,EVT-1,S1,fiber_cut,critical,Fiber cut
2026-11-01T08:00:00,EVT-1,S1,fiber_cut,critical,Still down
2026-11-01T12:00:00,EVT-1,S1,fiber_cut,cleared,fiber_cut cleared
2026-11-01T07:30:00,EVT-2,S1,battery_low,minor,Battery low
2026-11-01T09:00:00,EVT-3,S2,cell_down,major,Cell down
"""


@pytest.fixture
def log(tmp_path):
    p = tmp_path / "logs.csv"
    p.write_text(LOG)
    return p


def ids(site, at, log):
    return [e["event_id"] for e in find_outage_events(site, datetime.fromisoformat(at), log)]


def test_tool_matches_site_and_window(log):
    assert ids("S1", "2026-11-01T07:04", log) == []                 # before first alarm
    assert ids("S1", "2026-11-01T07:05", log) == ["EVT-1"]          # window starts at first alarm
    assert ids("S1", "2026-11-01T10:00", log) == ["EVT-1", "EVT-2"]  # minor alarm is returned too...
    assert find_outage_events("S1", datetime(2026, 11, 1, 10), log)[1]["implies"] is None  # ...but implies nothing
    assert ids("S1", "2026-11-01T12:01", log) == ["EVT-2"]          # fiber cut cleared, battery never cleared
    assert ids("S2", "2026-12-25T00:00", log) == ["EVT-3"]          # never cleared -> still active
    assert ids("S9", "2026-11-01T10:00", log) == []                 # other site


def test_tool_converts_aware_times_to_log_time(log):
    utc = datetime(2026, 11, 1, 2, 0, tzinfo=timezone.utc)  # 07:30 IST
    assert [e["event_id"] for e in find_outage_events("S1", utc, log)] == ["EVT-1", "EVT-2"]


def test_tool_agrees_with_dataset_labels():
    """Every P1/P2 network ticket sits in a matching outage; no other ticket does (except enterprise P2 by text)."""
    for f in ["tickets.csv", "tickets_test.csv"]:
        t = pd.read_csv(DATA_DIR / f, keep_default_na=False, parse_dates=["created_at"])
        for r in t.itertuples():
            floors = [e["implies"] for e in find_outage_events(r.site_id, r.created_at) if e["implies"]]
            if r.priority in ("P1", "P2") and r.related_event_id:
                assert min(floors) == r.priority, r.ticket_id
            else:
                assert not floors, r.ticket_id


def test_tool_is_a_langchain_tool():
    assert outage_lookup.name == "outage_lookup" and set(outage_lookup.args) == {"site_id", "at"}


# ---- agent ----
class FakeLLM:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.result


def state(category=Category.NETWORK, site="HYD-GB-002", at="2026-11-01T07:22:00", text="No network since 07:05"):
    return TicketState(ticket=Ticket(ticket_id="T1", text=text, site_id=site, created_at=at),
                       classification=ClassificationResult(summary="x", category=category, confidence=0.9, rationale="x"))


def llm_says(sev, conf=0.7, why="Looks like a single-user issue."):
    return FakeLLM(SeverityResult(severity=sev, confidence=conf, rationale=why))


def test_outage_floor_overrides_llm_and_cites_event():
    fake = llm_says(Severity.P3)
    result, events, err = S.assess(state(), llm=fake)  # TKT-00002: Gachibowli fiber cut EVT-003
    assert err is None and result.severity == Severity.P1 and result.matched_outage_ids == ["EVT-003"]
    assert "EVT-003" in result.rationale and result.confidence >= 0.9
    assert "EVT-003" in fake.calls[0][1][1]  # the LLM saw the evidence


def test_llm_can_go_higher_than_floor_but_never_lower():
    assert S.apply_evidence(SeverityResult(severity=Severity.P1, confidence=0.8, rationale="r"),
                            [dict(event_id="E", alarm_type="cell_down", severity="major", start="2026-11-01T09:00:00",
                                  implies="P2")], Category.NETWORK).severity == Severity.P1


def test_billing_ticket_during_outage_is_not_raised():
    result, _, _ = S.assess(state(category=Category.BILLING), llm=llm_says(Severity.P3))
    assert result.severity == Severity.P3 and result.matched_outage_ids == []


def test_quiet_site_uses_llm_answer():
    result, events, _ = S.assess(state(site="HYD-GB-002", at="2026-11-20T10:00:00"), llm=llm_says(Severity.P4, 0.95))
    assert events == [] and result.severity == Severity.P4 and result.matched_outage_ids == []


def test_llm_failure_during_outage_still_sets_p1(monkeypatch):
    monkeypatch.setattr(S, "_llm", lambda: FakeLLM(error=TimeoutError("slow")))
    update = S.severity(state())
    assert update["severity"].severity == Severity.P1 and "TimeoutError" in update["errors"][0]


def test_llm_failure_without_outage_goes_to_human_triage(monkeypatch):
    monkeypatch.setattr(S, "_llm", lambda: FakeLLM(error=TimeoutError("slow")))
    s = state(at="2026-11-20T10:00:00")
    update = S.severity(s)
    assert "severity" not in update and route(s.model_copy(update=update)) == Route.HUMAN_TRIAGE


LIVE = [  # (ticket_id in tickets.csv, expected priority)
    ("TKT-00002", "P1"),  # fiber cut
    ("TKT-00001", "P3"),  # minor alarm nearby must not raise it
]


@pytest.mark.live
@pytest.mark.parametrize("tid,expected", LIVE)
def test_live_dataset_tickets(tid, expected):
    r = pd.read_csv(DATA_DIR / "tickets.csv", keep_default_na=False).set_index("ticket_id").loc[tid]
    s = TicketState(ticket=Ticket(ticket_id=tid, text=r.text, site_id=r.site_id, service=r.service,
                                  customer_impact=r.customer_impact, created_at=r.created_at),
                    classification=ClassificationResult(summary="x", category=r.category, confidence=0.9, rationale="x"))
    result = S.severity(s)["severity"]
    assert result.severity.value == expected and result.rationale
