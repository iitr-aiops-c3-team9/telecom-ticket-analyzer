"""Where the project's data lives, and how to read the labelled ticket CSVs."""
from pathlib import Path

import pandas as pd

from agents.schemas import Ticket

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TICKET_FILES = {"train": "tickets.csv", "test": "tickets_test.csv"}


def load_tickets(split: str = "train") -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / TICKET_FILES[split], keep_default_na=False, parse_dates=["created_at"])


def ticket_from_row(row) -> Ticket:
    """Build a Ticket from one CSV row (an itertuples() row)."""
    return Ticket(ticket_id=row.ticket_id, text=row.text, site_id=row.site_id, region=row.region,
                  service=row.service, customer_impact=row.customer_impact, created_at=row.created_at)
