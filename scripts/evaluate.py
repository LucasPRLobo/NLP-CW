"""Scoring and comparisons for finished runs.

    # table of reader runs (EM/F1 overall and per type, seconds per question)
    python scripts/evaluate.py table results/runs/20261212_dev_*

    # paired comparison of two reader runs on the same questions (B minus A)
    python scripts/evaluate.py compare results/runs/<rrf run> results/runs/<hop2 run>

    # rescore a reader run with the official HotpotQA script (sanity check of our scorer)
    python scripts/evaluate.py official results/runs/<run>

    # retrieval metrics of retrieval runs
    python scripts/evaluate.py retrieval --slice dev data/runs/rrf_dev.json data/runs/hop2_dev.json

compare: EM difference with a paired bootstrap 95% CI (10,000 resamples of questions, seed 0) and an exact
McNemar test on the questions where exactly one run is right; per type as well. Uses per_question.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import _bootstrap  # noqa: F401
from common.data import gold_path, load_corpus, load_gold, load_questions, load_run, save_json
from eval.evaluation import run_official_eval, score_retrieval

N_BOOT, SEED = 10_000, 0


def load_reader_run(run_dir):
    run_dir = Path(run_dir)
    with open(run_dir / "config.json") as f:
        config = json.load(f)
    with open(run_dir / "metrics.json") as f:
        metrics = json.load(f)
    return config, metrics, pd.read_csv(run_dir / "per_question.csv", keep_default_na=False)


def table(run_dirs):
    rows = []
    for d in run_dirs:
        config, m, _ = load_reader_run(d)
        row = {"run": Path(d).name, "setting": config["setting"], "n": m["overall"]["n"],
               "EM": m["overall"]["em"], "F1": m["overall"]["f1"]}
        for t in ("bridge", "comparison"):
            if t in m:
                row[f"{t}_EM"], row[f"{t}_F1"] = m[t]["em"], m[t]["f1"]
        row["s/q"] = m.get("seconds_per_question")
        rows.append(row)
    print(pd.DataFrame(rows).set_index("run").round(2).to_string())


def paired(a, b):
    """a, b: arrays of 0/1 EM per question (same order). Returns diff (points), CI, gained, lost, McNemar p."""
    rng = np.random.default_rng(SEED)
    d = b - a
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boot = d[idx].mean(axis=1) * 100
    gained, lost = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
    return {"n": len(d), "em_a": 100 * a.mean(), "em_b": 100 * b.mean(), "diff": 100 * d.mean(),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "gained": gained, "lost": lost, "mcnemar_exact_p": float(p)}


def compare(run_a, run_b, out=None):
    ca, _, pa = load_reader_run(run_a)
    cb, _, pb = load_reader_run(run_b)
    assert ca["slice"] == cb["slice"], "runs on different slices"
    merged = pa.merge(pb, on=["id", "type"], suffixes=("_a", "_b"), validate="one_to_one")
    assert len(merged) == len(pa) == len(pb), "runs cover different questions"
    result = {"a": Path(run_a).name, "b": Path(run_b).name,
              "overall": paired(merged.em_a.to_numpy(), merged.em_b.to_numpy())}
    for t, g in merged.groupby("type"):
        result[t] = paired(g.em_a.to_numpy(), g.em_b.to_numpy())
    print(f"B = {result['b']}\nA = {result['a']}")
    for part in [k for k in result if k not in ("a", "b")]:
        r = result[part]
        print(f"  {part:10s} n={r['n']:5d}  EM {r['em_a']:.1f} -> {r['em_b']:.1f}  diff {r['diff']:+.1f} "
              f"[{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]  gained {r['gained']} lost {r['lost']}  "
              f"McNemar p={r['mcnemar_exact_p']:.2g}")
    if out:
        save_json(result, Path(out), indent=2)
        print("saved", out)
    return result


def official(run_dir):
    with open(Path(run_dir) / "config.json") as f:
        config = json.load(f)
    metrics, _ = run_official_eval(Path(run_dir) / "predictions.json", gold_path(config["slice"]))
    print({k: round(100 * v, 2) for k, v in metrics.items() if k in ("em", "f1", "prec", "recall")})


def retrieval(slice_name, run_paths):
    corpus = load_corpus(("pid", "title"))
    pid_to_title = dict(zip(corpus.pid, corpus.title))
    _, q = load_questions(slice_name)
    gold, qid_to_type = load_gold(slice_name), q["type"].to_dict()
    rows = {}
    for p in run_paths:
        _, s = score_retrieval(load_run(p), gold, qid_to_type, pid_to_title)
        for part in ("overall", "bridge", "comparison"):
            rows[(Path(p).stem, part)] = {k: s[part][k] for k in ("n", "both@2", "both@5", "both@10", "both@50",
                                                                   "any@10", "mean_gold@10")}
    print(pd.DataFrame(rows).T.round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table").add_argument("runs", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--out", default=None, help="save the comparison as JSON")
    sub.add_parser("official").add_argument("run")
    r = sub.add_parser("retrieval")
    r.add_argument("--slice", required=True)
    r.add_argument("runs", nargs="+")
    args = ap.parse_args()

    if args.cmd == "table":
        table(args.runs)
    elif args.cmd == "compare":
        compare(args.run_a, args.run_b, args.out)
    elif args.cmd == "official":
        official(args.run)
    else:
        retrieval(args.slice, args.runs)


if __name__ == "__main__":
    main()
