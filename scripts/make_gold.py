"""Write results/gold/<slice>_gold.json in the official HotpotQA format.

    python scripts/make_gold.py --slice tune pilot dev

The Dev gold file is only read by the scorers after a run has finished.
"""
import argparse

import _bootstrap  # noqa: F401
from common.data import gold_path, load_questions, save_json
from eval.evaluation import gold_converter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", nargs="+", required=True)
    args = ap.parse_args()
    for name in args.slice:
        _, rows = load_questions(name, columns=("answer", "supporting_facts"))
        gold = gold_converter(rows)
        save_json(gold, gold_path(name), indent=2)
        print(f"{name}: {len(gold)} questions -> {gold_path(name)}")


if __name__ == "__main__":
    main()
