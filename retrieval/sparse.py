"""BM25 (bm25s, lucene variant) over html.unescape(title) + ' ' + text, with English stopwords and stemming.
Moved from notebooks/03_retrieval/03_bm25.ipynb without changes to the logic."""
import html
import json

import bm25s
import Stemmer

from retrieval.helpers import collapse_by_title


def corpus_texts(corpus):
    """What BM25 and Contriever index: titles help for entity names."""
    return [html.unescape(title) + " " + text for title, text in zip(corpus.title, corpus.text)]


def build_bm25(corpus, cfg, out_dir):
    """Index the corpus and save the index, the row -> pid list and the settings to out_dir."""
    stemmer = Stemmer.Stemmer(cfg["stemmer"])
    texts = corpus_texts(corpus)
    tokens = bm25s.tokenize(texts, stopwords=cfg["stopwords"], stemmer=stemmer)
    retriever = bm25s.BM25(k1=cfg["k1"], b=cfg["b"], method=cfg["method"])
    retriever.index(tokens)

    out_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(out_dir)
    with open(out_dir / "pids.json", "w") as f:
        json.dump(corpus.pid.tolist(), f)
    with open(out_dir / "config.json", "w") as f:
        json.dump({"text": "html.unescape(title) + ' ' + text", "stopwords": cfg["stopwords"],
                   "stemmer": cfg["stemmer"], "k1": cfg["k1"], "b": cfg["b"],
                   "method": cfg["method"], "n_docs": len(texts)}, f, indent=2)
    return retriever


def load_bm25(index_dir, pids):
    """Load a saved index; checks it was built from the same corpus order."""
    with open(index_dir / "pids.json") as f:
        assert json.load(f) == pids, f"{index_dir} was built from a different corpus order"
    return bm25s.BM25.load(index_dir)


def bm25_search(retriever, questions, ids, pids, pid_to_title, cfg, retrieve_k, keep_k):
    """{qid: up to keep_k pids, best first, one pid per title}."""
    stemmer = Stemmer.Stemmer(cfg["stemmer"])
    tokens = bm25s.tokenize(questions, stopwords=cfg["stopwords"], stemmer=stemmer, show_progress=False)
    rows, _ = retriever.retrieve(tokens, k=retrieve_k, show_progress=False)
    return {qid: collapse_by_title([pids[r] for r in doc_rows], pid_to_title, keep=keep_k)
            for qid, doc_rows in zip(ids, rows)}
