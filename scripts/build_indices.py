"""Build the indices over the pooled corpus (all in corpus row order).

    python scripts/build_indices.py --bm25 --contriever --graph
    python scripts/build_indices.py --graph --out-root /tmp/check       # write elsewhere

  --bm25        data/indices/bm25/            bm25s index (a few minutes, CPU)
  --contriever  data/embeddings/contriever/   passages.npy, 509,315 x 768 float32 (~1.5 GB; long, GPU)
  --graph       data/graph/                   title-mention links and the reverse (inlink) index (~3 min, CPU)

Moved from 03_bm25, 03_contriever and 05_link_index without changes to the logic.
"""
import argparse
import json
import time
from array import array
from datetime import date
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from common.data import load_config, load_corpus
from common.paths import DATA_DIR


def build_contriever(corpus, out_dir):
    from retrieval.dense import MAX_LENGTH, MODEL_NAME, encode_texts
    from retrieval.sparse import corpus_texts
    pids = corpus.pid.tolist()
    start = time.time()
    passages = encode_texts(corpus_texts(corpus), show_progress=True)
    print(f"encoded {len(passages):,} passages in {(time.time() - start) / 60:.1f} min")
    assert passages.shape == (len(corpus), 768) and not np.isnan(passages).any()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "passages.npy", passages)
    with open(out_dir / "pids.json", "w") as f:
        json.dump(pids, f)
    with open(out_dir / "config.json", "w") as f:
        json.dump({"model": MODEL_NAME, "pooling": "mean", "max_length": MAX_LENGTH,
                   "similarity": "dot product", "text": "html.unescape(title) + ' ' + text",
                   "n_docs": len(pids), "dim": int(passages.shape[1])}, f, indent=2)


def build_graph(corpus, out_dir):
    from tqdm import tqdm
    from retrieval.graph import MAX_N, build_inlinks, build_key_index, find_mentions
    pids, titles, texts = corpus.pid.tolist(), corpus.title.tolist(), corpus.text.tolist()
    key_index = build_key_index(titles, range(len(titles)))       # keys -> row numbers

    src_full, dst_full = array("i"), array("i")
    src_extra, dst_extra = array("i"), array("i")
    for i, (title, text) in enumerate(tqdm(zip(titles, texts), total=len(texts), desc="linking")):
        m = find_mentions(text, key_index)
        full = m["full"]
        extra = (m["base"] | m["comma"]) - full
        for j in full:
            if titles[j] != title:                                  # no link to itself (or its nbsp twin)
                src_full.append(i); dst_full.append(j)
        for j in extra:
            if titles[j] != title:
                src_extra.append(i); dst_extra.append(j)

    src_full, dst_full = np.frombuffer(src_full, dtype=np.int32), np.frombuffer(dst_full, dtype=np.int32)
    src_all = np.concatenate([src_full, np.frombuffer(src_extra, dtype=np.int32)])
    dst_all = np.concatenate([dst_full, np.frombuffer(dst_extra, dtype=np.int32)])
    print(f"{len(src_full):,} links via full titles, {len(src_all):,} with the extra keys")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "links_full.npz", src=src_full, dst=dst_full)
    np.savez(out_dir / "links_all.npz", src=src_all, dst=dst_all)
    with open(out_dir / "pids.json", "w") as f:
        json.dump(pids, f)
    with open(out_dir / "config.json", "w") as f:
        json.dump({"built": str(date.today()), "n_paragraphs": len(pids), "key_rules": "retrieval/graph.py (keys v2)",
                   "links_full": int(len(src_full)), "links_all": int(len(src_all)), "max_n": MAX_N,
                   "keys_full": "whole title, lowercased word tokens (html-unescaped, nbsp -> space)",
                   "keys_extra": "title without trailing '(...)'; title cut at first comma",
                   "skipped_keys": "titles with no word outside brackets; single words that are stopwords "
                                   "(bm25s + scikit-learn), digits or 1 character; keys longer than max_n words",
                   "self_links": "removed (same title)"}, f, indent=2)
    for name, (src, dst) in {"full": (src_full, dst_full), "all": (src_all, dst_all)}.items():
        src_sorted, offsets = build_inlinks(src, dst, len(pids))
        assert offsets[-1] == len(src)
        np.savez(out_dir / f"inlinks_{name}.npz", src_sorted=src_sorted, offsets=offsets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bm25", action="store_true")
    ap.add_argument("--contriever", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--out-root", type=Path, default=DATA_DIR, help="folder that holds indices/, embeddings/, graph/")
    args = ap.parse_args()
    if not (args.bm25 or args.contriever or args.graph):
        ap.error("choose at least one of --bm25 --contriever --graph")

    corpus = load_corpus()
    if args.bm25:
        from retrieval.sparse import build_bm25
        build_bm25(corpus, load_config()["bm25"], args.out_root / "indices" / "bm25")
        print("BM25 index saved")
    if args.graph:
        build_graph(corpus, args.out_root / "graph")
        print("graph saved")
    if args.contriever:
        build_contriever(corpus, args.out_root / "embeddings" / "contriever")
        print("Contriever passages saved")


if __name__ == "__main__":
    main()
