"""Reciprocal rank fusion of two runs (moved from notebooks/03_retrieval/03_rrf.ipynb)."""
from collections import defaultdict

from retrieval.helpers import collapse_by_title


def rrf(run_a, run_b, pid_to_title, k=60, keep=50):
    """{qid: pids} fused by sum of 1 / (k + rank); ties broken by pid; one pid per title, keep the top `keep`."""
    assert run_a.keys() == run_b.keys()
    fused = {}
    for qid in run_a:
        scores = defaultdict(float)
        for rank, pid in enumerate(run_a[qid], start=1):
            scores[pid] += 1 / (k + rank)
        for rank, pid in enumerate(run_b[qid], start=1):
            scores[pid] += 1 / (k + rank)
        merged = sorted(scores, key=lambda p: (-scores[p], p))
        fused[qid] = collapse_by_title(merged, pid_to_title, keep=keep)
    return fused
