"""Run the severity agent on labelled tickets and report accuracy.

Uses the labelled category as input, so classification mistakes don't hide severity mistakes.
Tune prompts on --split train only; use --split test for the final numbers (TASK-19).
    python -m scripts.eval_severity --n 20
"""
import pandas as pd

from agents.dataset import ticket_from_row
from agents.schemas import ClassificationResult, TicketState
from agents.severity import assess
from scripts.eval_common import ERROR, load_labelled, parse_args, print_scores


def main():
    args = parse_args(__doc__)
    df = load_labelled(args)

    rows = []
    for r in df.itertuples():
        label = ClassificationResult(summary=r.text, category=r.category, confidence=1.0, rationale="label")
        out, _, err = assess(TicketState(ticket=ticket_from_row(r), classification=label))
        if out:
            got, conf, why = out.severity.value, out.confidence, out.rationale
            matched = ",".join(out.matched_outage_ids)
        else:
            got, conf, matched, why = ERROR, 0.0, "", err or ""
        rows.append((r.ticket_id, r.edge_case, r.category, r.priority, got, conf, matched, r.related_event_id, why,
                     r.text))
    res = pd.DataFrame(rows, columns=["id", "edge", "cat", "expected", "got", "conf", "matched", "related", "why",
                                      "text"])

    print_scores(res, args.split, extra_tables=[pd.crosstab(res.expected, res.got)])
    for r in res[~res.ok].itertuples():
        print(f"- {r.id} [{r.edge}/{r.cat}] expected {r.expected}, got {r.got} ({r.conf:.2f}): "
              f"{r.text[:80]} | {r.why[:120]}")
    print("\nSample reasons:")
    for r in res[res.matched != ""].head(3).itertuples():
        print(f"- {r.id} {r.got} [{r.matched}]: {r.why}")


if __name__ == "__main__":
    main()
