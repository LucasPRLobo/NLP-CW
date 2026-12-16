"""Build the pooled HotpotQA retrieval corpus -> data/corpus/pooled_corpus.parquet (+ corpus_stats.json)

    python scripts/build_corpus.py
    python scripts/build_corpus.py --out /tmp/check/pooled_corpus.parquet     # write elsewhere

All context paragraphs of the HotpotQA distractor train + validation splits, deduplicated on (title, text):
first within each split, then across splits (train first). pid = sha1(title + "\\x1f" + text)[:16].
Row order is the order every index uses (BM25, Contriever, graph). Moved from 01_construct_corpus.ipynb.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401
from common.data import hotpot
from common.paths import CORPUS_PATH

SEP = "\x1f"
PID_LEN = 16


def make_pid(title, text):
    return hashlib.sha1(f"{title}{SEP}{text}".encode("utf-8")).hexdigest()[:PID_LEN]


def build(dfs, split_names):
    corpus, sizes = [], {"raw_per_split": {}, "deduped_per_split": {}, "full_corpus": 0, "overlap": 0, "pooled_corpus": 0}
    for df, split in zip(dfs, split_names):
        rows = []
        for context in df["context"]:
            for title, sentence_list in zip(context["title"], context["sentences"]):
                rows.append((split, title, sentence_list, "".join(sentence_list)))
        split_corpus = pd.DataFrame(rows, columns=["split", "title", "sentence_list", "text"])
        sizes["raw_per_split"][split] = len(split_corpus)
        deduped = split_corpus.drop_duplicates(subset=["title", "text"])
        sizes["deduped_per_split"][split] = len(deduped)
        corpus.append(deduped)

    full = pd.concat(corpus, ignore_index=True)
    sizes["full_corpus"] = len(full)
    sizes["overlap"] = int(full.duplicated(subset=["title", "text"]).sum())
    pooled = full.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
    pooled["pid"] = [make_pid(t, x) for t, x in zip(pooled.title, pooled.text)]
    pooled = pooled[["pid", "title", "sentence_list", "text"]]
    sizes["pooled_corpus"] = len(pooled)
    return pooled, sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=CORPUS_PATH)
    args = ap.parse_args()

    ds = hotpot()
    dfs = [ds[s].select_columns(["context"]).to_pandas() for s in ("train", "validation")]
    corpus, sizes = build(dfs, ["train", "validation"])
    assert corpus.pid.is_unique, "pid collision"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(args.out, index=False)
    with open(args.out.parent / "corpus_stats.json", "w") as f:
        json.dump(sizes, f, indent=2)
    print(f"{len(corpus):,} paragraphs -> {args.out}\n{json.dumps(sizes, indent=2)}")


if __name__ == "__main__":
    main()
