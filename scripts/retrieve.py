"""Hop-1 retrieval: BM25, Contriever and their RRF fusion -> data/runs/{bm25,contriever,rrf}_<slice>.json

    python scripts/retrieve.py --slice dev
    python scripts/retrieve.py --slice tune --runs-dir /tmp/check     # write elsewhere (e.g. to compare)

Needs the BM25 index and Contriever passages (scripts/build_indices.py). Each run is {qid: [50 pids]},
best first, one pid per title. If the slice has a gold file, retrieval metrics are printed and saved.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from common.data import gold_path, load_config, load_corpus, load_gold, load_questions, save_json
from common.paths import BM25_DIR, EMB_DIR, RETRIEVAL_RESULTS_DIR, RUNS_DIR
from eval.evaluation import score_retrieval


def check_run(run, ids, pid_to_title, keep_k):
    assert list(run) == ids, "every question, in slice order"
    assert all(len(r) == len(set(r)) <= keep_k for r in run.values()), "no repeats, at most keep_k"
    assert all(len({pid_to_title[p] for p in r}) == len(r) for r in run.values()), "one pid per title"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["bm25", "contriever", "rrf"],
                    choices=["bm25", "contriever", "rrf"])
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--results-dir", type=Path, default=RETRIEVAL_RESULTS_DIR)
    args = ap.parse_args()

    cfg = load_config()
    h1 = cfg["hop1"]
    corpus = load_corpus()
    pids = corpus.pid.tolist()
    pid_to_title = dict(zip(corpus.pid, corpus.title))

    bm25 = passages = None
    if "bm25" in args.methods:
        from retrieval.sparse import load_bm25
        bm25 = load_bm25(BM25_DIR, pids)
    if "contriever" in args.methods:
        import json
        with open(EMB_DIR / "pids.json") as f:
            assert json.load(f) == pids, "saved embeddings do not match the corpus order"
        passages = np.load(EMB_DIR / "passages.npy")
        assert passages.shape == (len(pids), 768)

    for name in args.slice:
        ids, q = load_questions(name)
        questions = q["question"].tolist()
        runs = {}
        if "bm25" in args.methods:
            from retrieval.sparse import bm25_search
            runs["bm25"] = bm25_search(bm25, questions, ids, pids, pid_to_title, cfg["bm25"],
                                       h1["retrieve_k"], h1["keep_k"])
        if "contriever" in args.methods:
            from retrieval.dense import dense_search
            runs["contriever"] = dense_search(questions, ids, passages, pids, pid_to_title,
                                              h1["retrieve_k"], h1["keep_k"], cfg["contriever"]["chunk"])
        if "rrf" in args.methods:
            from common.data import load_run
            from retrieval.fusion import rrf
            parts = [runs.get(m) or load_run(args.runs_dir / f"{m}_{name}.json") for m in ("bm25", "contriever")]
            runs["rrf"] = rrf(*parts, pid_to_title, k=h1["rrf_k"], keep=h1["keep_k"])

        has_gold = gold_path(name).exists()
        gold = load_gold(name) if has_gold else None
        qid_to_type = q["type"].to_dict()
        for method, run in runs.items():
            check_run(run, ids, pid_to_title, h1["keep_k"])
            out = args.runs_dir / f"{method}_{name}.json"
            save_json(run, out)
            line = f"{name} {method}: {len(run)} questions -> {out}"
            if has_gold:
                _, summary = score_retrieval(run, gold, qid_to_type, pid_to_title)
                save_json(summary, args.results_dir / f"{method}_{name}.json", indent=2)
                line += f"  both@10 {summary['overall']['both@10']:.1f}  both@50 {summary['overall']['both@50']:.1f}"
            print(line)
        if has_gold and len(runs) > 1:
            print(pd.DataFrame({m: score_retrieval(r, gold, qid_to_type, pid_to_title)[1]["overall"]
                                for m, r in runs.items()}).T.round(2).to_string())


if __name__ == "__main__":
    main()
