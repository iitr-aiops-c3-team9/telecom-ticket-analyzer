"""Run the severity agent on labelled tickets and report accuracy.

Uses the labelled category as input, so classification mistakes don't hide severity mistakes.
Tune prompts on --split train only; use --split test for the final numbers (TASK-19).
    python scripts/eval_severity.py --n 20
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.schemas import ClassificationResult, Ticket, TicketState  # noqa: E402
from agents.severity import assess  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--n", type=int, default=0, help="sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(DATA / ("tickets.csv" if args.split == "train" else "tickets_test.csv"), keep_default_na=False)
    df = df[df.edge_case != "empty"]  # empty text never reaches the agent
    if args.n:
        df = df.sample(min(args.n, len(df)), random_state=args.seed)

    rows = []
    for r in df.itertuples():
        s = TicketState(ticket=Ticket(ticket_id=r.ticket_id, text=r.text, site_id=r.site_id, region=r.region,
                                      service=r.service, customer_impact=r.customer_impact, created_at=r.created_at),
                        classification=ClassificationResult(summary=r.text, category=r.category, confidence=1.0,
                                                            rationale="label"))
        out, _, err = assess(s)
        rows.append((r.ticket_id, r.edge_case, r.category, r.priority, out.severity.value if out else "ERROR",
                     out.confidence if out else 0.0, ",".join(out.matched_outage_ids) if out else "",
                     r.related_event_id, (out.rationale if out else err) or "", r.text))
    res = pd.DataFrame(rows, columns=["id", "edge", "cat", "expected", "got", "conf", "matched", "related", "why", "text"])
    res["ok"] = res.expected == res.got

    print(f"{args.split}: {res.ok.sum()}/{len(res)} correct ({res.ok.mean():.0%}); "
          f"low confidence (<0.6): {(res.conf < 0.6).sum()}; errors: {(res.got == 'ERROR').sum()}")
    print(pd.crosstab(res.expected, res.got).to_string())
    print(res.groupby("edge").ok.agg(["sum", "count"]).to_string())
    for r in res[~res.ok].itertuples():
        print(f"- {r.id} [{r.edge}/{r.cat}] expected {r.expected}, got {r.got} ({r.conf:.2f}): {r.text[:80]} | {r.why[:120]}")
    print("\nSample reasons:")
    for r in res[res.matched != ""].head(3).itertuples():
        print(f"- {r.id} {r.got} [{r.matched}]: {r.why}")


if __name__ == "__main__":
    main()
