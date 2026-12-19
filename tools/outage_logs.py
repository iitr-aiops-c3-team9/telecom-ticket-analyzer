"""Outage-log lookup tool (TASK-11): which alarm events were active at a site at a given time."""
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.dataset import DATA_DIR
from agents.schemas import LOCAL_TZ

LOGS = DATA_DIR / "outage_logs.csv"
EVENT_KEY = ["event_id", "site_id"]
IMPACT = {"critical": "P1", "major": "P2"}  # NOC severity -> lowest ticket priority it allows; minor -> none


def load_events(path: Path | str = LOGS) -> pd.DataFrame:
    """One row per event: site, alarm type, severity, first alarm and clear time (NaT if still open).

    Cached, but re-read when the file changes (e.g. after regenerating data in a running app).
    """
    path = Path(path)
    return _parse_events(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _parse_events(path: Path, _mtime_ns: int) -> pd.DataFrame:
    logs = pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=False)
    logs = logs[logs.event_id != ""]  # routine noise rows have no event
    alarms, cleared = logs[logs.severity != "cleared"], logs[logs.severity == "cleared"]
    by_event = alarms.groupby(EVENT_KEY)
    return (by_event[["alarm_type", "severity", "message"]].first()
            .join(by_event.timestamp.min().rename("start"))
            .join(cleared.groupby(EVENT_KEY).timestamp.min().rename("end"))
            .reset_index())


def find_outage_events(site_id: str, at: datetime, path: Path | str = LOGS) -> list[dict]:
    """Events at `site_id` whose window (first alarm .. cleared) contains `at`."""
    if at.tzinfo:
        at = at.astimezone(LOCAL_TZ).replace(tzinfo=None)  # log timestamps are local NOC time without an offset
    ev = load_events(path)
    hit = ev[(ev.site_id == site_id) & (ev.start <= at) & (ev.end.isna() | (at <= ev.end))]
    return [{"event_id": r.event_id, "alarm_type": r.alarm_type, "noc_severity": r.severity,
             "start": r.start.isoformat(), "end": None if pd.isna(r.end) else r.end.isoformat(),
             "message": r.message, "implies": IMPACT.get(r.severity)}
            for r in hit.sort_values("start").itertuples()]


@tool
def outage_lookup(site_id: str, at: str) -> list[dict]:
    """Find alarm events active at a cell site at a time (ISO 8601). Returns event id, type, NOC severity and window."""
    return find_outage_events(site_id, datetime.fromisoformat(at))
