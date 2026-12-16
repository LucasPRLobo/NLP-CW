"""Reader runs: Llama-3.1-8B-Instruct (4-bit) answers every question of a slice under one context setting.

    python scripts/read.py --slice dev --setting hop2_top10
    python scripts/read.py --slice dev --setting hop2_top10 rrf_top10 closed_book oracle    # one after another
    python scripts/read.py --slice pilot --setting rrf_top10 --limit 20 --out-dir /tmp/check  # quick check

Settings:
  closed_book  no paragraphs
  rrf_top10    top 10 of data/runs/rrf_<slice>.json  (hop 1 only, the baseline)
  hop2_top10   top 10 of data/runs/hop2_<slice>.json (the main system)
  iter_top10   top 10 of data/runs/iter_<slice>.json (iterative dense second hop, baseline)
  oracle       the 2 gold paragraphs (upper bound for the reader; reads the gold supporting facts)
  distractor   the 10 paragraphs given with the question (2 gold + 8 distractors)

Writes results/runs/<YYYYMMDD>_<slice>_<setting>_<prompt>/ with predictions.json (official format),
per_question.csv, metrics.json and config.json. Answers are appended to answers.partial.jsonl as they are
produced: rerun the same command (same --run-id if the date changed) to continue an interrupted run.
Only one GPU job at a time on 8 GB: the reader takes about 6.6 GB.
"""
import argparse
import json
import time
from datetime import date
from pathlib import Path

import _bootstrap  # noqa: F401
from common.data import gold_titles, load_config, load_corpus, load_gold, load_questions, load_run
from common.paths import RESULTS_RUNS_DIR, RUNS_DIR
from eval.evaluation import score_answers, write_predictions
from reader.reader import MAX_NEW_TOKENS, MODEL_REPO, MODEL_REVISION, answer, load_prompt

RETRIEVAL_SETTINGS = {"rrf_top10": "rrf", "hop2_top10": "hop2", "iter_top10": "iter"}
SETTINGS = ["closed_book", "rrf_top10", "hop2_top10", "iter_top10", "oracle", "distractor"]


def context_builder(setting, slice_name, q, runs_dir, top_k):
    """Function qid -> list of {"title", "text"} paragraphs (or None for closed-book)."""
    if setting == "closed_book":
        return lambda qid: None

    if setting in RETRIEVAL_SETTINGS:
        run = load_run(runs_dir / f"{RETRIEVAL_SETTINGS[setting]}_{slice_name}.json")
        corpus = load_corpus().set_index("pid")
        return lambda qid: [{"title": corpus.at[pid, "title"], "text": corpus.at[pid, "text"]}
                            for pid in run[qid][:top_k]]

    def distractor(qid):
        context = q.at[qid, "context"]
        return [{"title": t, "text": "".join(s)} for t, s in zip(context["title"], context["sentences"])]
    if setting == "distractor":
        return distractor

    if setting == "oracle":
        titles = gold_titles(load_gold(slice_name))
        return lambda qid: [p for p in distractor(qid) if p["title"] in titles[qid]]
    raise ValueError(setting)


def run_reader(setting, slice_name, ids, q, prompt, args, top_k):
    run_id = args.run_id or f"{date.today():%Y%m%d}_{slice_name}_{setting}_{prompt['version']}"
    if args.limit:
        run_id += f"_first{args.limit}"
    run_dir = args.out_dir / run_id
    if (run_dir / "predictions.json").exists() and not args.overwrite:
        print(f"{run_dir} already finished; pass --overwrite to redo it")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    # resume: answers already produced for this run
    partial = run_dir / "answers.partial.jsonl"
    answers, seconds = {}, {}
    if partial.exists() and not args.overwrite:
        with open(partial) as f:
            for line in f:
                row = json.loads(line)
                answers[row["id"]], seconds[row["id"]] = row["answer"], row["seconds"]
        print(f"{run_id}: resuming, {len(answers)} of {len(ids)} already answered")
    elif partial.exists():
        partial.unlink()

    get_paragraphs = context_builder(setting, slice_name, q, args.runs_dir, top_k)
    todo = [qid for qid in ids if qid not in answers]
    with open(partial, "a") as f:
        for i, qid in enumerate(todo, start=1):
            start = time.time()
            answers[qid] = answer(q.at[qid, "question"], get_paragraphs(qid), prompt)
            seconds[qid] = time.time() - start
            f.write(json.dumps({"id": qid, "answer": answers[qid], "seconds": seconds[qid]}) + "\n")
            f.flush()
            if i % 250 == 0 or i == len(todo):
                done = len(ids) - len(todo) + i
                print(f"  {setting}: {done}/{len(ids)}  {sum(seconds.values()) / len(seconds):.2f} s/q", flush=True)

    predictions = write_predictions(answers, ids, run_dir / "predictions.json")
    config = {"run_id": run_id, "slice": slice_name, "n": len(ids), "setting": setting,
              "top_k": top_k if setting in RETRIEVAL_SETTINGS else None,
              "retrieval_run": f"{RETRIEVAL_SETTINGS[setting]}_{slice_name}.json" if setting in RETRIEVAL_SETTINGS else None,
              "model": MODEL_REPO, "revision": MODEL_REVISION,
              "prompt_version": prompt["version"], "prompt_sha1": prompt["sha1"],
              "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS}}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    summary = {"seconds_per_question": sum(seconds.values()) / len(seconds)}
    if args.no_score:
        print(f"{setting}: {len(ids)} answers -> {run_dir.name} (not scored)")
    else:
        gold = load_gold(slice_name)
        if args.limit:
            gold = [g for g in gold if g["_id"] in answers]
        per_question, scores = score_answers(predictions, gold, q["type"].to_dict())
        per_question.to_csv(run_dir / "per_question.csv", index=False)
        summary = scores | summary
        print(f"{setting:12s} EM {scores['overall']['em']:5.1f}  F1 {scores['overall']['f1']:5.1f}  "
              f"(bridge {scores['bridge']['em']:.1f} / comparison {scores['comparison']['em']:.1f} EM)  "
              f"{summary['seconds_per_question']:.2f} s/q  -> {run_dir.name}")
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    partial.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", required=True)
    ap.add_argument("--setting", nargs="+", required=True, choices=SETTINGS)
    ap.add_argument("--prompt", default=None, help="prompt version in prompts/ (default: configs/frozen.yaml)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (checks)")
    ap.add_argument("--run-id", default=None, help="run folder name (to resume a run started on another day)")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="where the retrieval runs are read")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_RUNS_DIR)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="skip scoring (no gold file needed)")
    args = ap.parse_args()
    if args.run_id and len(args.setting) > 1:
        ap.error("--run-id works with a single --setting")

    cfg = load_config()["reader"]
    assert (MODEL_REPO, MODEL_REVISION) == (cfg["model"], cfg["revision"]), "reader/reader.py and the config disagree"
    prompt = load_prompt(args.prompt or cfg["prompt"])
    columns = ("question", "type", "context") if {"oracle", "distractor"} & set(args.setting) else ("question", "type")
    ids, q = load_questions(args.slice, columns=columns)
    if args.limit:
        ids = ids[:args.limit]
    for setting in args.setting:
        run_reader(setting, args.slice, ids, q, prompt, args, cfg["top_k"])


if __name__ == "__main__":
    main()
