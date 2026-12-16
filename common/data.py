"""Loading questions, slices, gold files, the corpus and the frozen config.

Slices: "pilot", "tune", "probe_train", "reserve" are frozen lists of HotpotQA *train* ids (splits/*.json).
"dev" is the full HotpotQA distractor validation split (7,405 questions), in dataset order.
Dev labels are only read to score final runs; nothing here uses them for a decision.
"""
import json

import pandas as pd
import yaml

from common.paths import CONFIG_PATH, CORPUS_PATH, GOLD_DIR, SPLITS_DIR

DATASET = ("hotpotqa/hotpot_qa", "distractor")
DEV = "dev"

_dataset = None


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def hotpot():
    """The HF HotpotQA distractor dataset (loaded once)."""
    global _dataset
    if _dataset is None:
        from datasets import load_dataset
        _dataset = load_dataset(*DATASET)
    return _dataset


def split_of(slice_name):
    return "validation" if slice_name == DEV else "train"


def slice_ids(slice_name):
    """Question ids of a slice, in its fixed order."""
    if slice_name == DEV:
        return list(hotpot()["validation"]["id"])
    with open(SPLITS_DIR / f"{slice_name}.json") as f:
        return json.load(f)


def load_questions(slice_name, columns=("question", "type")):
    """DataFrame indexed by id, rows in slice order, with the given HotpotQA columns."""
    ids = slice_ids(slice_name)
    df = (hotpot()[split_of(slice_name)]
          .select_columns(["id", *columns])
          .to_pandas().set_index("id").loc[ids])
    return ids, df


def gold_path(slice_name):
    return GOLD_DIR / f"{slice_name}_gold.json"


def load_gold(slice_name):
    path = gold_path(slice_name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/make_gold.py --slice {slice_name}")
    with open(path) as f:
        return json.load(f)


def gold_titles(gold):
    return {g["_id"]: {t for t, _ in g["supporting_facts"]} for g in gold}


def load_corpus(columns=("pid", "title", "text")):
    return pd.read_parquet(CORPUS_PATH, columns=list(columns))


def load_run(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=float)
