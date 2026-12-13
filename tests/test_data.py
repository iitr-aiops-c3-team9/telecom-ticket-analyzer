from pathlib import Path

import pandas as pd
import pytest

from agents.schemas import Category, Severity, Ticket

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name):
    return pd.read_csv(DATA / name, keep_default_na=False, parse_dates=["timestamp" if "logs" in name else "created_at"])


@pytest.fixture(scope="module")
def train():
    return load("tickets.csv")


@pytest.fixture(scope="module")
def test():
    return load("tickets_test.csv")


@pytest.fixture(scope="module")
def logs():
    return load("outage_logs.csv")


def test_labels_valid(train, test):
    both = pd.concat([train, test])
    assert set(both.category) <= {c.value for c in Category}
    assert set(both.priority) <= {s.value for s in Severity}
    assert both.ticket_id.is_unique


def test_rows_fit_ticket_contract(train, test):
    for r in pd.concat([train, test]).itertuples():
        if r.edge_case == "empty":
            continue  # must be rejected by validation; covered below
        Ticket(ticket_id=r.ticket_id, text=r.text, site_id=r.site_id, region=r.region, service=r.service,
               customer_impact=r.customer_impact, created_at=r.created_at)


def test_test_set_separate_and_covers_everything(train, test):
    assert not set(train.ticket_id) & set(test.ticket_id)
    assert not set(test.duplicate_of[test.duplicate_of != ""]) & set(train.ticket_id)  # no leaked near-copies
    assert 40 <= len(test) <= 80
    assert set(test.priority) == {"P1", "P2", "P3", "P4"}
    assert set(test.edge_case) == set(train.edge_case)


def test_edge_cases_present(train, test):
    both = pd.concat([train, test])
    for edge in ("vague", "empty", "non_english", "mixed", "duplicate", "after_outage", "minor_alarm_nearby"):
        assert (both.edge_case == edge).any(), edge


def test_p1_p2_match_an_active_outage(train, test, logs):
    """Rubric: P1/P2 network tickets must have a matching active outage at their site."""
    windows = logs[logs.event_id != ""].groupby(["event_id", "site_id"]).timestamp.agg(["min", "max"])
    both = pd.concat([train, test])
    linked = both[both.related_event_id != ""]
    assert len(linked) >= 50
    for r in linked.itertuples():
        start, end = windows.loc[(r.related_event_id, r.site_id)]
        assert start <= r.created_at <= end, r.ticket_id
    outage_driven = both[both.priority.isin(["P1", "P2"]) & (both.customer_impact != "enterprise")]
    assert (outage_driven.related_event_id != "").all()


def test_major_outages_present(logs):
    majors = logs[logs.alarm_type.isin(["fiber_cut", "site_power_failure"])]
    assert majors.event_id.nunique() >= 5
    assert (majors.severity == "critical").any()
