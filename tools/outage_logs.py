"""Outage-log lookup tool (TASK-11): which alarm events were active at a site at a given time."""
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from langchain_core.tools import tool

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOGS = DATA_DIR / "outage_logs.csv"
LOG_TZ = ZoneInfo("Asia/Kolkata")  # log timestamps are local NOC time without an offset
IMPACT = {"critical": "P1", "major": "P2"}  # NOC severity -> lowest ticket priority it allows; minor -> none


@lru_cache(maxsize=4)
def load_events(path: Path | str = LOGS) -> pd.DataFrame:
    """One row per event: site, alarm type, severity, first alarm and clear time (NaT if still open)."""
    logs = pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=False)
    logs = logs[logs.event_id != ""]  # routine noise rows have no event
    alarms, cleared = logs[logs.severity != "cleared"], logs[logs.severity == "cleared"]
    events = alarms.groupby(["event_id", "site_id"]).agg(
        alarm_type=("alarm_type", "first"), severity=("severity", "first"),
        start=("timestamp", "min"), message=("message", "first")).reset_index()
    ends = cleared.groupby(["event_id", "site_id"]).timestamp.min().rename("end")
    return events.join(ends, on=["event_id", "site_id"])


def find_outage_events(site_id: str, at: datetime, path: Path | str = LOGS) -> list[dict]:
    """Events at `site_id` whose window (first alarm .. cleared) contains `at`."""
    if at.tzinfo:
        at = at.astimezone(LOG_TZ).replace(tzinfo=None)
    ev = load_events(path)
    hit = ev[(ev.site_id == site_id) & (ev.start <= at) & (ev.end.isna() | (at <= ev.end))]
    return [dict(event_id=r.event_id, alarm_type=r.alarm_type, severity=r.severity,
                 start=r.start.isoformat(), end=None if pd.isna(r.end) else r.end.isoformat(),
                 message=r.message, implies=IMPACT.get(r.severity))
            for r in hit.sort_values("start").itertuples()]


@tool
def outage_lookup(site_id: str, at: str) -> list[dict]:
    """Find alarm events active at a cell site at a time (ISO 8601). Returns event id, type, NOC severity and window."""
    return find_outage_events(site_id, datetime.fromisoformat(at))
