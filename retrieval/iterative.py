"""Iterative dense second hop (baseline for hop 2): an untrained, MDR-style "second query".

For each of the top-B hop-1 paragraphs, the second query is the question followed by that paragraph
(question + " " + title + " " + text, encoded by the same Contriever model as the passages; the question
comes first so it survives truncation at 256 tokens). Each query retrieves from the whole corpus; a
paragraph's score is its best dot product over the B queries. Titles already in the hop-1 top 10 are
dropped. The result is merged with hop 1 exactly as hop 2 is (retrieval.hop2.merge), so both baselines
fill the same 10 reader slots.

Differences from MDR (Xiong et al., 2021): no trained query encoder, no beam-score summing, no reranker;
this is the zero-training version of the same idea, to compare against title links.
"""
import html

import numpy as np

from retrieval.dense import encode_queries


def second_query(question, pid, pid_to_title, pid_to_text):
    return f"{question} {html.unescape(pid_to_title[pid])} {pid_to_text[pid]}"


def top_rows_scores(query_vecs, passages, k, chunk=100):
    """Row indices and dot products of the k best passages per query, best first."""
    rows_out, scores_out = [], []
    for start in range(0, len(query_vecs), chunk):
        scores = query_vecs[start:start + chunk] @ passages.T
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        rows_out.append(np.take_along_axis(top, order, axis=1))
        scores_out.append(np.take_along_axis(top_scores, order, axis=1))
    return np.vstack(rows_out), np.vstack(scores_out)


def iterative_hop(questions, hop1, max_beams, passages, pids, pid_to_title, pid_to_text,
                  retrieve_k=80, keep_k=50, chunk=100):
    """questions: {qid: text}; hop1: {qid: ranked pids}.
    Returns {B: {qid: second-hop pids, best first, one per title, none from the hop-1 top 10}} for B = 1..max_beams
    (all beam counts from one encoding pass: beam b's query only depends on the b-th hop-1 paragraph)."""
    index, texts = [], []
    for qid, q in questions.items():
        for b, pid in enumerate(hop1[qid][:max_beams]):
            index.append((qid, b))
            texts.append(second_query(q, pid, pid_to_title, pid_to_text))
    vecs = np.asarray(encode_queries(texts), dtype=np.float32)
    rows, scores = top_rows_scores(vecs, passages, retrieve_k, chunk)

    per_beam = {}                                    # (qid, b) -> [(pid, score), ...]
    for (qid, b), r, s in zip(index, rows, scores):
        per_beam[(qid, b)] = [(pids[i], float(x)) for i, x in zip(r, s)]

    out = {}
    for B in range(1, max_beams + 1):
        run = {}
        for qid in questions:
            excluded = {pid_to_title[p] for p in hop1[qid][:10]}
            best = {}                                # title -> (score, pid): best score over the B queries
            for b in range(B):
                for pid, score in per_beam.get((qid, b), []):
                    t = pid_to_title[pid]
                    if t in excluded:
                        continue
                    if t not in best or score > best[t][0]:
                        best[t] = (score, pid)
            ranked = sorted(best.values(), key=lambda x: (-x[0], x[1]))
            run[qid] = [pid for _, pid in ranked[:keep_k]]
        out[B] = run
    return out
