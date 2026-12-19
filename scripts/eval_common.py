"""Shared by the eval scripts: command line, labelled-ticket loading and the score summary."""
import argparse

import pandas as pd

from agents.dataset import TICKET_FILES, load_tickets
from agents.schemas import CONFIDENCE_THRESHOLD

ERROR = "ERROR"  # the `got` value of a ticket whose agent call failed


def parse_args(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--split", choices=list(TICKET_FILES), default="train")
    ap.add_argument("--n", type=int, default=0, help="sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    return ap.parse_args()


def load_labelled(args: argparse.Namespace, exclude_texts=()) -> pd.DataFrame:
    """Tickets of the chosen split, minus empty ones (they never reach an agent), optionally sampled."""
    df = load_tickets(args.split)
    df = df[(df.edge_case != "empty") & ~df.text.isin(exclude_texts)]
    return df.sample(min(args.n, len(df)), random_state=args.seed) if args.n else df


def print_scores(res: pd.DataFrame, split: str, extra_tables=()) -> None:
    """`res` needs columns edge, expected, got, conf. Adds `ok`; prints overall accuracy, any `extra_tables`,
    then per-edge-case accuracy."""
    res["ok"] = res.expected == res.got
    print(f"{split}: {res.ok.sum()}/{len(res)} correct ({res.ok.mean():.0%}); "
          f"low confidence (<{CONFIDENCE_THRESHOLD}): {(res.conf < CONFIDENCE_THRESHOLD).sum()}; "
          f"errors: {(res.got == ERROR).sum()}")
    for table in extra_tables:
        print(table.to_string())
    print(res.groupby("edge").ok.agg(["sum", "count"]).to_string())
