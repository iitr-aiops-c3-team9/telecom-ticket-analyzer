"""Run the classification agent on labelled tickets and report accuracy.

Tune prompts on --split train only; use --split test for the final numbers (TASK-19).
    python scripts/eval_classification.py --n 10            # 10 random training tickets
    python scripts/eval_classification.py --split test      # whole held-out test set
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.classification import EXAMPLES, classify_text  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--n", type=int, default=0, help="sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(DATA / ("tickets.csv" if args.split == "train" else "tickets_test.csv"), keep_default_na=False)
    df = df[(df.edge_case != "empty") & ~df.text.isin([t for t, _ in EXAMPLES])]  # empty text never reaches the agent
    if args.n:
        df = df.sample(min(args.n, len(df)), random_state=args.seed)

    rows = []
    for r in df.itertuples():
        try:
            out = classify_text(r.text)
            rows.append((r.ticket_id, r.edge_case, r.category, out.category.value, out.confidence, out.summary, r.text))
        except Exception as e:
            rows.append((r.ticket_id, r.edge_case, r.category, "ERROR", 0.0, str(e)[:80], r.text))
    res = pd.DataFrame(rows, columns=["id", "edge", "expected", "got", "conf", "summary", "text"])
    res["ok"] = res.expected == res.got

    print(f"{args.split}: {res.ok.sum()}/{len(res)} correct ({res.ok.mean():.0%}); "
          f"low confidence (<0.6): {(res.conf < 0.6).sum()}; errors: {(res.got == 'ERROR').sum()}")
    print(res.groupby("edge").ok.agg(["sum", "count"]).to_string())
    wrong = res[~res.ok]
    if len(wrong):
        print("\nMismatches:")
        for r in wrong.itertuples():
            print(f"- {r.id} [{r.edge}] expected {r.expected}, got {r.got} ({r.conf:.2f}): {r.text[:90]}")
    print("\nSample summaries:")
    for r in res.head(5).itertuples():
        print(f"- {r.id}: {r.summary}")


if __name__ == "__main__":
    main()
