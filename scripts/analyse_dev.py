"""Error analysis of the final Dev runs (report, Analysis section). Reads saved outputs only: no GPU, no data/.

    python scripts/analyse_dev.py            # prints the tables and writes results/analysis/dev_error_analysis.json

Inputs: results/runs/20261211_dev_*_v2/per_question.csv, results/retrieval/hop2_dev_ranks.csv and, for the
snap-to-title check, the tune hop-2 run with results/graph/hop2_tune_ranks.csv; for EmbQA-lite, the pilot run in
results/embqa/bm25_pilot_main/.

Gold paragraphs in each top 10: the merged list is RRF 1-7, then the three best hop-2 paragraphs, then the rest of
RRF. Hop-2 candidates never include a title already in the RRF top 10, so merged ranks 11-13 are RRF ranks 8-10.
RRF top 10 = merged ranks 1-7 and 11-13; hop-2 top 10 = merged ranks 1-10. The script checks the resulting
both@10 and any@10 against results/retrieval/hop2_dev.json before using them.

Boundary error: a wrong answer (EM 0) where, after the official normalisation, the prediction is a strict
whole-word sub-span of the gold answer (too short) or the reverse (too long); yes/no answers are excluded.
Lenient EM = EM + boundary errors. It is an upper bound on what answer formatting could recover.
"""
import json
import re

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from common.data import save_json
from common.paths import GRAPH_RESULTS_DIR, RESULTS_DIR, RESULTS_RUNS_DIR, RETRIEVAL_RESULTS_DIR
from eval.hotpot_evaluate_v1 import exact_match_score, normalize_answer
from evaluate import paired

DEV_RUN = "20261211_dev_{}_v2"
SETTINGS = ("closed_book", "rrf_top10", "iter_top10", "hop2_top10", "oracle")
TUNE_RUN = "20261205_tune_hop2_top10_v2"
OUT_PATH = RESULTS_DIR / "analysis" / "dev_error_analysis.json"
YES_NO = {"yes", "no"}


def inside(a, b):
    """a is a strict whole-word sub-span of b (both already normalised)."""
    return bool(a) and a != b and f" {a} " in f" {b} "


def boundary_kind(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in YES_NO or g in YES_NO:
        return ""
    return "too_short" if inside(p, g) else "too_long" if inside(g, p) else ""


def load_run(name):
    df = pd.read_csv(RESULTS_RUNS_DIR / name / "per_question.csv", keep_default_na=False).set_index("id")
    df["boundary"] = [boundary_kind(p, g) if em == 0 else "" for p, g, em in zip(df.pred, df.gold, df.em)]
    df["lenient"] = ((df.em == 1) | (df.boundary != "")).astype(float)
    return df


def gold_counts(ranks):
    """Gold paragraphs (0, 1, 2) in the RRF top 10 and in the hop-2 top 10, per question."""
    r = ranks[["rank_gold_1", "rank_gold_2"]]
    hop2 = (r <= 10).sum(axis=1)
    rrf = ((r <= 7) | ((r >= 11) & (r <= 13))).sum(axis=1)
    return rrf, hop2


def check_counts(df):
    with open(RETRIEVAL_RESULTS_DIR / "hop2_dev.json") as f:
        saved = json.load(f)
    for col, key in (("rrf_gold", "rrf_metrics"), ("hop2_gold", "metrics")):
        for part in ("overall", "bridge", "comparison"):
            x = df[col] if part == "overall" else df.loc[df.type == part, col]
            assert abs(100 * (x == 2).mean() - saved[key][part]["both@10"]) < 1e-6, (col, part, "both@10")
            assert abs(100 * (x >= 1).mean() - saved[key][part]["any@10"]) < 1e-6, (col, part, "any@10")


def pct(x):
    return round(100 * float(np.mean(x)), 1)


def transition(df):
    """EM before/after hop 2, by what hop 2 did to the gold paragraphs in the top 10."""
    change = np.select([df.hop2_gold > df.rrf_gold, df.hop2_gold < df.rrf_gold], ["added", "lost"], "same")
    label = np.select([(change == "added") & (df.hop2_gold == 2), change == "added", change == "lost",
                       df.hop2_gold == 2], ["pair completed", "added, still incomplete", "gold displaced",
                                            "both already there"], "unchanged, incomplete")
    out = {}
    for name, g in df.groupby(label):
        gained, lost = int(((g.em_hop2 == 1) & (g.em_rrf == 0)).sum()), int(((g.em_hop2 == 0) & (g.em_rrf == 1)).sum())
        out[name] = {"n": len(g), "share": round(100 * len(g) / len(df), 1), "em_rrf": pct(g.em_rrf),
                     "em_hop2": pct(g.em_hop2), "em_oracle": pct(g.em_oracle), "gained": gained, "lost": lost,
                     "net": gained - lost, "em_points": round(100 * (gained - lost) / len(df), 2)}
    return out


def error_split(df):
    """Split the hop-2 errors: gold missing from the top 10, or both present and the answer is a boundary / other error."""
    e = df[df.em_hop2 == 0]
    missing = e.hop2_gold < 2
    b = e.boundary_hop2 != ""
    parts = {"retrieval_miss": missing, "retrieval_miss_boundary": missing & b, "both_present_boundary": ~missing & b,
             "both_present_other": ~missing & ~b, "all_boundary": b, "too_short": e.boundary_hop2 == "too_short",
             "too_long": e.boundary_hop2 == "too_long", "oracle_also_wrong": e.em_oracle == 0}
    return {"errors": len(e), **{k: {"n": int(v.sum()), "share": pct(v)} for k, v in parts.items()}}


def oracle_gap(df):
    """Questions the oracle gets right and hop 2 gets wrong (and the reverse), by whether both golds were retrieved."""
    both = df.hop2_gold == 2
    lose, win = (df.em_oracle == 1) & (df.em_hop2 == 0), (df.em_oracle == 0) & (df.em_hop2 == 1)
    net = lambda m: round(100 * (int((lose & m).sum()) - int((win & m).sum())) / len(df), 1)  # noqa: E731
    return {"gap_em": round(100 * (df.em_oracle.mean() - df.em_hop2.mean()), 1),
            "points_gold_missing": net(~both), "points_both_present": net(both),
            "both_present": {"n": int(both.sum()), "em_hop2": pct(df.em_hop2[both]), "em_oracle": pct(df.em_oracle[both]),
                             "em_rrf": pct(df.em_rrf[both])},
            "gold_missing": {"n": int((~both).sum()), "em_hop2": pct(df.em_hop2[~both]),
                             "em_oracle": pct(df.em_oracle[~both])}}


def comparison_split(df):
    """Comparison questions by gold answer format, and how often yes/no questions are answered yes."""
    c = df[df.type == "comparison"]
    yn = c.gold.map(normalize_answer).isin(YES_NO)
    pred = c.pred_hop2.map(normalize_answer)
    return {"yes_no": {"n": int(yn.sum()), "em_hop2": pct(c.em_hop2[yn]), "em_oracle": pct(c.em_oracle[yn]),
                       "gold_yes": pct(c.gold[yn].map(normalize_answer) == "yes"), "pred_yes": pct(pred[yn] == "yes"),
                       "pred_not_yes_no": pct(~pred[yn].isin(YES_NO))},
            "other": {"n": int((~yn).sum()), "em_hop2": pct(c.em_hop2[~yn]), "em_oracle": pct(c.em_oracle[~yn])}}


def snap_to_title_tune():
    """Replace the tune hop-2 answer by the gold-paragraph title that contains it (or that it contains).
    Uses the gold titles, so it is the best case for a title-based post-processing rule."""
    run = load_run(TUNE_RUN)
    ranks = pd.read_csv(GRAPH_RESULTS_DIR / "hop2_tune_ranks.csv").set_index("id").loc[run.index]
    new_em = []
    for pred, gold, t1, t2 in zip(run.pred, run.gold, ranks.gold_1, ranks.gold_2):
        p, g = normalize_answer(pred), normalize_answer(gold)
        titles = [normalize_answer(re.sub(r"&amp;", "&", t)) for t in (t1, t2)]
        longer, shorter = [t for t in titles if inside(p, t)], [t for t in titles if inside(t, p)]
        new = longer[0] if len(longer) == 1 else shorter[0] if len(shorter) == 1 and not longer else p
        new_em.append(float((p if p in YES_NO else new) == g))
    new_em = np.array(new_em)
    return {"n": len(run), "em": pct(run.em), "em_snapped": pct(new_em),
            "fixed": int(((new_em == 1) & (run.em == 0)).sum()), "broken": int(((new_em == 0) & (run.em == 1)).sum())}


def retrieval_misses(df, ranks):
    """Questions still missing a gold paragraph in the hop-2 top 10: is it anywhere in the merged top 50?
    Also: questions where one gold paragraph left the top 10 and the other entered it (count unchanged)."""
    r = ranks[["rank_gold_1", "rank_gold_2"]]
    miss = df.hop2_gold < 2
    rrf, hop2 = (r <= 7) | ((r >= 11) & (r <= 13)), r <= 10
    displaced = (rrf & ~hop2).any(axis=1)
    return {"n_incomplete": int(miss.sum()), "outside_top50": pct(r[miss].isna().any(axis=1)),
            "any_gold_displaced": {"n": int(displaced.sum()), "share": pct(displaced)},
            "swapped_one_for_other": int((displaced & (df.hop2_gold == df.rrf_gold)).sum())}


def embqa_pilot():
    """EmbQA-lite against plain retrieval-only answering on the pilot slice (BM25 first stage)."""
    folder = RESULTS_DIR / "embqa" / "bm25_pilot_main"
    with open(folder / "per_question.json") as f:
        rows = json.load(f)
    with open(folder / "summary.json") as f:
        summary = json.load(f)
    em = {k: np.array([float(exact_match_score(q["predictions"][k], q["gold"])) for q in rows])
          for k in ("retrieval_only", "embqa_lite")}
    return {"em": {k: round(v["overall"]["em"], 1) for k, v in summary["answers"].items()},
            "both@10": {k: round(v["overall"]["both@10"], 1) for k, v in summary["retrieval"].items()},
            "embqa_lite_vs_retrieval_only": paired(em["retrieval_only"], em["embqa_lite"])}


def main():
    runs = {s: load_run(DEV_RUN.format(s)) for s in SETTINGS}
    ids = runs["hop2_top10"].index
    ranks = pd.read_csv(RETRIEVAL_RESULTS_DIR / "hop2_dev_ranks.csv").set_index("id").loc[ids]
    df = pd.DataFrame({"type": runs["hop2_top10"].type, "gold": runs["hop2_top10"].gold})
    df["rrf_gold"], df["hop2_gold"] = gold_counts(ranks)
    check_counts(df)
    for short, s in (("rrf", "rrf_top10"), ("hop2", "hop2_top10"), ("oracle", "oracle")):
        r = runs[s].loc[ids]
        df[f"em_{short}"], df[f"pred_{short}"], df[f"boundary_{short}"] = r.em, r.pred, r.boundary

    parts = {"overall": df, **{t: g for t, g in df.groupby("type")}}
    report = {
        "transition": {k: transition(g) for k, g in parts.items()},
        "error_split_hop2": {k: error_split(g) for k, g in parts.items()},
        "oracle_gap": {k: oracle_gap(g) for k, g in parts.items()},
        "comparison_split": comparison_split(df),
        "lenient": {s: {"em": pct(r.em), "lenient_em": pct(r.lenient), "too_short": pct(r.boundary == "too_short"),
                        "too_long": pct(r.boundary == "too_long")} for s, r in runs.items()},
        "lenient_hop2_vs_rrf": paired(runs["rrf_top10"].lenient.loc[ids].to_numpy(),
                                      runs["hop2_top10"].lenient.to_numpy()),
        "retrieval_misses_hop2": retrieval_misses(df, ranks),
        "snap_to_title_tune": snap_to_title_tune(),
        "embqa_pilot": embqa_pilot(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, OUT_PATH, indent=1)
    for name in ("transition", "error_split_hop2"):
        for part, rows in report[name].items():
            rows = {k: v for k, v in rows.items() if isinstance(v, dict)}
            print(f"\n{name} - {part}\n{pd.DataFrame(rows).T.to_string()}")
    for name in ("oracle_gap", "comparison_split", "lenient", "lenient_hop2_vs_rrf", "retrieval_misses_hop2",
                 "snap_to_title_tune", "embqa_pilot"):
        print(f"\n{name}\n{json.dumps(report[name], indent=1)}")
    print("\nsaved", OUT_PATH)


if __name__ == "__main__":
    main()
