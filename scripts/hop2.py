"""Hop 2 with the frozen settings -> data/runs/hop2_<slice>.json

    python scripts/hop2.py --slice dev
    python scripts/hop2.py --slice tune --runs-dir /tmp/check        # write elsewhere (e.g. to compare)

Reads data/runs/rrf_<slice>.json (scripts/retrieve.py). For each question: title-link candidates of the
RRF top 10, Contriever top k_prefilter, cross-encoder rerank, final list = RRF top m + hop-2 order until 10,
then the rest (50 pids, one per title). Uses about 1.7 GB of GPU memory: free it before running the reader.
If the slice has a gold file, retrieval metrics and per-question gold ranks are saved too.
"""
import argparse
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from common.data import gold_path, load_config, load_corpus, load_gold, load_questions, load_run, save_json
from common.paths import EMB_DIR, GRAPH_DATA_DIR, RETRIEVAL_RESULTS_DIR, RUNS_DIR
from eval.evaluation import score_retrieval
from retrieval.dense import encode_queries
from retrieval.hop2 import Hop2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", required=True)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where rrf_<slice>.json is read and hop2 written")
    ap.add_argument("--results-dir", type=Path, default=RETRIEVAL_RESULTS_DIR)
    args = ap.parse_args()

    cfg = load_config()["hop2"]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    assert cfg["pairs"] == "plain", "only plain pairs are implemented in the script (chain pairs: see the notebook)"
    t0 = time.time()
    ids, q = load_questions(args.slice)
    rrf = load_run(args.runs_dir / f"rrf_{args.slice}.json")
    assert list(rrf) == ids, "rrf run does not match the slice"

    hop2 = Hop2(load_corpus(), GRAPH_DATA_DIR, EMB_DIR, cfg)
    print(f"loaded corpus, graph and embeddings in {time.time() - t0:.0f} s")

    # 1. candidates
    t = time.time()
    cands = {qid: hop2.candidates(q.at[qid, "question"], rrf[qid][:10]) for qid in ids}
    sizes = [len(c) for c in cands.values()]
    print(f"candidates: mean {np.mean(sizes):.0f}, p95 {np.percentile(sizes, 95):.0f}, "
          f"{sum(s == 0 for s in sizes)} questions with none ({time.time() - t:.0f} s)")

    # 2. Contriever prefilter (queries encoded together, like the passages' model and settings)
    q_emb = np.asarray(encode_queries(q["question"].tolist()), dtype=np.float32)
    prefiltered = {qid: hop2.prefilter(cands[qid], q_emb[i])[0][:cfg["k_prefilter"]] for i, qid in enumerate(ids)}

    # 3. cross-encoder rerank
    order, ce_s_per_q = hop2.ce_rank(q["question"].to_dict(), prefiltered)

    # 4. merge
    run = {qid: hop2.merge(rrf[qid], order.get(qid, []), cfg["m"], cfg["keep_k"]) for qid in ids}
    assert list(run) == ids
    assert all(len({hop2.pid_to_title[p] for p in r}) == len(r) for r in run.values()), "one pid per title"

    out = args.runs_dir / f"hop2_{args.slice}.json"
    save_json(run, out)
    total = time.time() - t0
    print(f"saved {out}; cross-encoder {ce_s_per_q:.3f} s/q, total {total / 60:.1f} min")

    info = {"slice": args.slice, "n": len(ids), "config": cfg, "ce_seconds_per_question": ce_s_per_q,
            "total_seconds": total, "candidates_mean": float(np.mean(sizes)),
            "candidates_p95": float(np.percentile(sizes, 95))}
    if gold_path(args.slice).exists():
        gold = load_gold(args.slice)
        qid_to_type = q["type"].to_dict()
        per_q, summary = score_retrieval(run, gold, qid_to_type, hop2.pid_to_title)
        _, rrf_summary = score_retrieval({k: rrf[k][:50] for k in ids}, gold, qid_to_type, hop2.pid_to_title)
        info |= {"metrics": summary, "rrf_metrics": rrf_summary}
        per_q.to_csv(args.results_dir / f"hop2_{args.slice}_ranks.csv", index=False)
        for part in ("overall", "bridge", "comparison"):
            print(f"  {part:10s} both@10  rrf {rrf_summary[part]['both@10']:.1f} -> hop2 {summary[part]['both@10']:.1f}")
    save_json(info, args.results_dir / f"hop2_{args.slice}.json", indent=2)


if __name__ == "__main__":
    main()
