"""Iterative dense second hop (baseline for hop 2) -> data/runs/iter_<slice>.json

    # tune: every beam count and merge point; the best (by overall both@10) is saved as the run
    python scripts/iterative.py --slice tune --beams 1 2 3 --m 5 6 7 8 9

    # any other slice: the configuration chosen on tune
    python scripts/iterative.py --slice dev --beams 2 --m 7

Reads data/runs/rrf_<slice>.json. Second queries = question + each of the top-B RRF paragraphs, encoded with
Contriever, searched over the whole corpus, merged with hop 1 by the same rule as hop 2 (retrieval.hop2.merge).
GPU only for encoding the queries (~1 GB, a few minutes). If the slice has a gold file, saves
results/retrieval/iterative_<slice>.json with every configuration's metrics and, when data/runs/hop2_<slice>.json
exists, hop 2's metrics on the same questions for comparison.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from common.data import gold_path, gold_titles, load_corpus, load_gold, load_questions, load_run, save_json
from common.paths import EMB_DIR, RETRIEVAL_RESULTS_DIR, RUNS_DIR
from eval.evaluation import score_retrieval
from retrieval.hop2 import merge
from retrieval.iterative import iterative_hop


def summarise(run, label, gold, qid_to_type, pid_to_title, rrf, **info):
    _, s = score_retrieval(run, gold, qid_to_type, pid_to_title)
    gt = gold_titles(gold)
    displaced = np.mean([bool((gt[q] & {pid_to_title[p] for p in rrf[q][:10]}) - {pid_to_title[p] for p in run[q][:10]})
                         for q in run]) * 100
    return {"config": label, **info,
            "both@10": round(s["overall"]["both@10"], 1), "bridge_both@10": round(s["bridge"]["both@10"], 1),
            "comparison_both@10": round(s["comparison"]["both@10"], 1), "any@10": round(s["overall"]["any@10"], 1),
            "mean_gold@10": round(s["overall"]["mean_gold@10"], 2), "both@50": round(s["overall"]["both@50"], 1),
            "displaced_%": round(displaced, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", required=True)
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--m", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--results-dir", type=Path, default=RETRIEVAL_RESULTS_DIR)
    args = ap.parse_args()
    if args.slice == "dev" and (len(args.beams) > 1 or len(args.m) > 1):
        ap.error("on dev pass the single --beams and --m chosen on tune (no selection on Dev)")

    t0 = time.time()
    ids, q = load_questions(args.slice)
    rrf = load_run(args.runs_dir / f"rrf_{args.slice}.json")
    assert list(rrf) == ids
    corpus = load_corpus()
    pids = corpus.pid.tolist()
    pid_to_title = dict(zip(corpus.pid, corpus.title))
    pid_to_text = dict(zip(corpus.pid, corpus.text))
    with open(EMB_DIR / "pids.json") as f:
        assert json.load(f) == pids, "embeddings are in a different order than the corpus"
    passages = np.load(EMB_DIR / "passages.npy")

    second = iterative_hop(q["question"].to_dict(), rrf, max(args.beams), passages, pids, pid_to_title, pid_to_text)
    s_per_q = (time.time() - t0) / len(ids)
    runs = {(B, m): {qid: merge(rrf[qid], second[B][qid], m, pid_to_title) for qid in ids}
            for B in args.beams for m in args.m}
    print(f"second hop for {len(ids)} questions, {len(runs)} configurations ({time.time() - t0:.0f} s)")

    info = {"slice": args.slice, "beams": args.beams, "m": args.m, "seconds_per_question_incl_loading": s_per_q}
    best = next(iter(runs))
    if gold_path(args.slice).exists():
        gold, qid_to_type = load_gold(args.slice), q["type"].to_dict()
        rows = [summarise({k: rrf[k][:50] for k in ids}, "rrf", gold, qid_to_type, pid_to_title, rrf, beams=0, m=10)]
        hop2_path = args.runs_dir / f"hop2_{args.slice}.json"
        if hop2_path.exists():
            rows.append(summarise(load_run(hop2_path), "hop2 (title links + CE, m=7)", gold, qid_to_type,
                                  pid_to_title, rrf, beams=None, m=7))
        for (B, m), run in runs.items():
            rows.append(summarise(run, f"iter_B{B}_m{m}", gold, qid_to_type, pid_to_title, rrf, beams=B, m=m))
        table = pd.DataFrame(rows).set_index("config")
        # where the missing gold lands: bridge questions with exactly one gold title in the RRF top 10
        gt = gold_titles(gold)
        main = [i for i in ids if qid_to_type[i] == "bridge" and len(gt[i] & {pid_to_title[p] for p in rrf[i][:10]}) == 1]
        missing_recall = {}
        for B in args.beams:
            ranks = []
            for i in main:
                miss = next(iter(gt[i] - {pid_to_title[p] for p in rrf[i][:10]}))
                titles = [pid_to_title[p] for p in second[B][i]]
                ranks.append(titles.index(miss) + 1 if miss in titles else None)
            missing_recall[f"B{B}"] = {f"recall@{k}": round(100 * sum(r is not None and r <= k for r in ranks) / len(main), 1)
                                       for k in (1, 3, 5, 10, 50)}
        info["missing_gold_recall"] = {"n_questions": len(main), **missing_recall}
        print(f"missing gold in the second-hop list ({len(main)} questions):", missing_recall)
        print(table.to_string())
        it = table[table.index.str.startswith("iter_")]
        best_label = it["both@10"].idxmax()
        best = (int(it.loc[best_label, "beams"]), int(it.loc[best_label, "m"]))
        info |= {"table": table.reset_index().to_dict(orient="records"), "best": best_label}
        print("best:", best_label)
        save_json(info, args.results_dir / f"iterative_{args.slice}.json", indent=2)

    out = args.runs_dir / f"iter_{args.slice}.json"
    save_json(runs[best], out)
    print(f"saved {out} (B={best[0]}, m={best[1]})")


if __name__ == "__main__":
    main()
