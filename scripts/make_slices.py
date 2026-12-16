"""Frozen train slices -> splits/{pilot,tune,probe_train,reserve}.json + manifest.json

    python scripts/make_slices.py
    python scripts/make_slices.py --out-dir /tmp/check/splits      # write elsewhere

Pool: hard HotpotQA train questions, minus the 22 with a supporting fact that points past the end of its
paragraph. Each type is shuffled once (seed 27) and cut into consecutive pieces: pilot 160/40,
tune 800/200, probe_train 8000/2000 (bridge/comparison); the rest is the reserve. Dev ids are only used to
check that no Dev question is in a slice. Moved from 01_make_slices.ipynb.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401
from common.data import hotpot, load_corpus
from common.paths import SPLITS_DIR

SEED = 27
SLICE_COUNTS = {
    "pilot": {"bridge": 160, "comparison": 40},
    "tune": {"bridge": 800, "comparison": 200},
    "probe_train": {"bridge": 8000, "comparison": 2000},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=SPLITS_DIR)
    args = ap.parse_args()

    ds = hotpot()
    train_q = ds["train"].select_columns(["id", "type", "level", "supporting_facts"]).to_pandas()
    validation_ids = set(ds["validation"]["id"])
    corpus = load_corpus(("title", "sentence_list"))

    title_to_lens = defaultdict(list)
    for title, sentence_list in zip(corpus.title, corpus.sentence_list):
        title_to_lens[title].append(len(sentence_list))

    def has_invalid_fact(sf):
        return any(not any(sent_id < n for n in title_to_lens.get(title, []))
                   for title, sent_id in zip(sf["title"], sf["sent_id"]))

    invalid_ids = set(train_q.id[train_q.supporting_facts.map(has_invalid_fact)])
    n_invalid_hard = int(train_q.id.isin(invalid_ids)[train_q.level == "hard"].sum())
    assert len(invalid_ids) == 22 and n_invalid_hard == 4

    pool = train_q[(train_q.level == "hard") & ~train_q.id.isin(invalid_ids)]
    pool = pool[["id", "type"]].sort_values("id").reset_index(drop=True)
    shuffled = {qtype: group.sample(frac=1, random_state=SEED).id.tolist() for qtype, group in pool.groupby("type")}

    slices, start = {}, {qtype: 0 for qtype in shuffled}
    for name, counts in SLICE_COUNTS.items():
        ids = []
        for qtype, n in counts.items():
            piece = shuffled[qtype][start[qtype]:start[qtype] + n]
            assert len(piece) == n, f"not enough {qtype} questions for {name}"
            ids += piece
            start[qtype] += n
        slices[name] = ids
    slices["reserve"] = [qid for qtype in shuffled for qid in shuffled[qtype][start[qtype]:]]
    slices = {name: pd.Series(ids).sample(frac=1, random_state=SEED).tolist() for name, ids in slices.items()}

    id_to_type = dict(zip(pool.id, pool.type))
    all_ids = [qid for ids in slices.values() for qid in ids]
    assert len(all_ids) == len(set(all_ids)), "slices overlap"
    assert set(all_ids) == set(pool.id), "slices do not cover the pool exactly"
    assert not set(all_ids) & validation_ids, "Dev question in a slice"
    for name, counts in SLICE_COUNTS.items():
        got = pd.Series([id_to_type[q] for q in slices[name]]).value_counts().to_dict()
        assert got == counts, f"{name}: {got} != {counts}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in slices.items():
        with open(args.out_dir / f"{name}.json", "w") as f:
            json.dump(ids, f, indent=0)
    manifest = {
        "source": "hotpotqa/hotpot_qa distractor, train split",
        "filter": "level == 'hard', excluding questions with invalid supporting facts",
        "excluded_invalid_supporting_facts": n_invalid_hard,
        "pool_size": len(pool),
        "seed": SEED,
        "counts": {name: pd.Series([id_to_type[q] for q in ids]).value_counts().to_dict()
                   for name, ids in slices.items()},
    }
    with open(args.out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
