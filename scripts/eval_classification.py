"""Run the classification agent on labelled tickets and report accuracy.

Tune prompts on --split train only; use --split test for the final numbers (TASK-19).
    python -m scripts.eval_classification --n 10            # 10 random training tickets
    python -m scripts.eval_classification --split test      # whole held-out test set
"""
import pandas as pd

from agents.classification import EXAMPLES, classify_text
from scripts.eval_common import ERROR, load_labelled, parse_args, print_scores


def main():
    args = parse_args(__doc__)
    df = load_labelled(args, exclude_texts=[t for t, _ in EXAMPLES])

    rows = []
    for r in df.itertuples():
        try:
            out = classify_text(r.text)
            rows.append((r.ticket_id, r.edge_case, r.category, out.category.value, out.confidence, out.summary, r.text))
        except Exception as e:  # one failed call should not stop the whole run
            rows.append((r.ticket_id, r.edge_case, r.category, ERROR, 0.0, str(e)[:80], r.text))
    res = pd.DataFrame(rows, columns=["id", "edge", "expected", "got", "conf", "summary", "text"])

    print_scores(res, args.split)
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
