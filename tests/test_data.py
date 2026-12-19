import pandas as pd
import pytest

from agents.dataset import load_tickets, ticket_from_row
from agents.schemas import Category, Severity
from tools.outage_logs import LOGS


@pytest.fixture(scope="module")
def tickets():
    """(train, test, both)"""
    train, test = load_tickets("train"), load_tickets("test")
    return train, test, pd.concat([train, test])


@pytest.fixture(scope="module")
def logs():
    return pd.read_csv(LOGS, keep_default_na=False, parse_dates=["timestamp"])


def test_labels_valid(tickets):
    *_, both = tickets
    assert set(both.category) <= set(Category)
    assert set(both.priority) <= set(Severity)
    assert both.ticket_id.is_unique


def test_rows_fit_ticket_contract(tickets):
    *_, both = tickets
    for r in both[both.edge_case != "empty"].itertuples():  # empty text must be rejected; see test_schemas
        ticket_from_row(r)


def test_test_set_separate_and_covers_everything(tickets):
    train, test, _ = tickets
    assert not set(train.ticket_id) & set(test.ticket_id)
    assert not set(test.duplicate_of[test.duplicate_of != ""]) & set(train.ticket_id)  # no leaked near-copies
    assert 40 <= len(test) <= 80
    assert set(test.priority) == set(Severity)
    assert set(test.edge_case) == set(train.edge_case)


def test_edge_cases_present(tickets):
    *_, both = tickets
    for edge in ("vague", "empty", "non_english", "mixed", "duplicate", "after_outage", "minor_alarm_nearby"):
        assert (both.edge_case == edge).any(), edge


def test_p1_p2_match_an_active_outage(tickets, logs):
    """Rubric: P1/P2 network tickets must have a matching active outage at their site."""
    *_, both = tickets
    windows = logs[logs.event_id != ""].groupby(["event_id", "site_id"]).timestamp.agg(["min", "max"])
    linked = both[both.related_event_id != ""]
    assert len(linked) >= 50
    for r in linked.itertuples():
        start, end = windows.loc[(r.related_event_id, r.site_id)]
        assert start <= r.created_at <= end, r.ticket_id
    outage_driven = both[both.priority.isin([Severity.P1, Severity.P2]) & (both.customer_impact != "enterprise")]
    assert (outage_driven.related_event_id != "").all()


def test_major_outages_present(logs):
    majors = logs[logs.alarm_type.isin(["fiber_cut", "site_power_failure"])]
    assert majors.event_id.nunique() >= 5
    assert (majors.severity == "critical").any()
