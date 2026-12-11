"""Hop 2: title-link candidates from the hop-1 top 10, Contriever prefilter, cross-encoder rerank, merge.
Moved from notebooks/05_graph_hop/05_hop2_rerank.ipynb (frozen configuration only: plain pairs, m = 7).
The sweep, chain pairs and routing analysis stay in the notebook."""
import html
import json
import time
from collections import defaultdict

import numpy as np

from retrieval.graph import build_key_index, inlinks, mentioned


class Hop2:
    """Holds the corpus, title-key index, backward-link index and memory-mapped Contriever passages."""

    def __init__(self, corpus, graph_dir, emb_dir, cfg):
        self.cfg = cfg
        self.pids = corpus["pid"].tolist()
        self.pid_to_idx = {p: i for i, p in enumerate(self.pids)}   # row number: same in corpus, graph and embeddings
        self.pid_to_title = dict(zip(corpus["pid"], corpus["title"]))
        self.pid_to_text = dict(zip(corpus["pid"], corpus["text"]))
        self.key_index = build_key_index(corpus["title"], corpus["pid"])

        with open(graph_dir / "pids.json") as f:
            assert json.load(f) == self.pids, "data/graph was built from a different corpus order"
        inl = np.load(graph_dir / "inlinks_full.npz")
        self.src_sorted, self.offsets = inl["src_sorted"], inl["offsets"]
        self.in_degree = np.diff(self.offsets)

        with open(emb_dir / "pids.json") as f:
            assert json.load(f) == self.pids, "embeddings are in a different order than the corpus"
        self.passages = np.load(emb_dir / "passages.npy", mmap_mode="r")
        self.ce = None

    # ---- step 1: candidates ----
    def candidates(self, question, top10):
        """{candidate pid: set of parents}. A parent is the top-10 pid that links to (forward) or is mentioned
        by (backward) the candidate, or "question" for titles the question names.
        One pid per title; titles already in the top 10 are dropped."""
        kinds, backward_cap = tuple(self.cfg["forward_kinds"]), self.cfg["backward_cap"]
        pid_to_title = self.pid_to_title
        top10_titles = {pid_to_title[p] for p in top10}
        parents = defaultdict(set)                       # title -> parents
        by_title = {}                                    # title -> the pid we keep for it

        def add(pid, parent):
            title = pid_to_title[pid]
            if title in top10_titles:
                return
            by_title.setdefault(title, pid)              # nbsp twins: keep the first pid seen
            parents[title].add(parent)

        for p in top10:
            for c in sorted(mentioned(self.pid_to_text[p], self.key_index, kinds)):   # forward (sorted: a set's
                # order changes between processes, and it decides which nbsp twin of a title is kept)
                if pid_to_title[c] != pid_to_title[p]:
                    add(c, p)
            j = self.pid_to_idx[p]
            if self.in_degree[j] <= backward_cap:                                # backward (not for hubs)
                for k in inlinks(j, self.src_sorted, self.offsets):
                    add(self.pids[k], p)
        for c in sorted(mentioned(question, self.key_index, kinds)):             # named in the question
            add(c, "question")

        return {by_title[t]: ps for t, ps in parents.items()}

    # ---- step 2: Contriever prefilter ----
    def prefilter(self, cand, q_vec):
        """Candidate pids sorted by Contriever dot product with the question (best first), with their scores."""
        cand_pids = list(cand)
        if not cand_pids:
            return [], np.empty(0, dtype=np.float32)
        rows = np.array([self.pid_to_idx[p] for p in cand_pids])
        order = np.argsort(rows)                          # read the memory-mapped rows in disk order
        emb = self.passages[rows[order]]
        scores = np.empty(len(rows), dtype=np.float32)
        scores[order] = emb @ q_vec
        best = np.argsort(-scores)
        return [cand_pids[i] for i in best], scores[best]

    # ---- step 3: cross-encoder rerank ----
    def load_cross_encoder(self, device="cuda"):
        from sentence_transformers import CrossEncoder
        self.ce = CrossEncoder(self.cfg["cross_encoder"], revision=self.cfg["cross_encoder_revision"],
                               max_length=self.cfg["ce_max_length"], device=device)
        return self.ce

    def passage(self, pid):
        """Title + text, as the cross-encoder sees a paragraph (title unescaped like in the reader prompt)."""
        return f"{html.unescape(self.pid_to_title[pid])} {self.pid_to_text[pid]}"

    def ce_rank(self, questions, prefiltered):
        """questions: {qid: text}; prefiltered: {qid: [pids]}. All pairs scored in one call (as in the notebook);
        per question, candidates sorted by score. Returns ({qid: [pids]}, seconds per question)."""
        if self.ce is None:
            self.load_cross_encoder()
        pairs, index = [], []
        for qid, cand_pids in prefiltered.items():
            for c in cand_pids:
                pairs.append((questions[qid], self.passage(c)))
                index.append((qid, c))
        start = time.time()
        scores = self.ce.predict(pairs, batch_size=self.cfg["ce_batch_size"], show_progress_bar=True)
        best = defaultdict(dict)
        for (qid, c), s in zip(index, scores):
            best[qid][c] = max(float(s), best[qid].get(c, float("-inf")))
        order = {qid: sorted(d, key=d.get, reverse=True) for qid, d in best.items()}
        return order, (time.time() - start) / max(len(prefiltered), 1)

    # ---- step 4: merge ----
    def merge(self, hop1, hop2_order, m, n_keep=50):
        return merge(hop1, hop2_order, m, self.pid_to_title, n_keep)


def merge(hop1, hop2_order, m, pid_to_title, n_keep=50):
    """Top-m hop-1 pids, then hop-2 pids until 10, then the rest of hop 1 and hop 2 (distinct titles).
    Shared by hop 2 and the iterative dense baseline, so both fill the same 10 slots the same way."""
    final, seen = [], set()

    def push(p):
        t = pid_to_title[p]
        if t not in seen:
            seen.add(t)
            final.append(p)

    for p in hop1[:m]:
        push(p)
    for p in hop2_order:
        if len(final) >= 10:
            break
        push(p)
    for p in hop1[m:] + hop2_order:
        push(p)
    return final[:n_keep]
