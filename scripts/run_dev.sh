#!/usr/bin/env bash
# Final Dev run (frozen system, Dev used once). Runs every step in order and stops at the first error.
# Re-running is safe: read.py resumes from answers.partial.jsonl; use --run-id to resume a run started
# on an earlier day (its folder name is printed in the log).
#   bash scripts/run_dev.sh 2>&1 | tee logs/dev_$(date +%Y%m%d_%H%M).log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}   # python of the activated environment; override with PY=/path/to/python

echo "commit: $(git rev-parse HEAD)  dirty tracked files: $(git status --porcelain --untracked-files=no | wc -l)"
echo "start: $(date)"

$PY scripts/make_gold.py --slice dev
$PY scripts/retrieve.py  --slice dev                    # bm25, contriever, rrf  (~minutes)
$PY scripts/hop2.py      --slice dev                    # title links + CE      (~10 min)
$PY scripts/iterative.py --slice dev --beams 1 --m 9    # baseline, retrieval only (settings fixed on tune)

# Reader: most important settings first, so a crash late in the night still leaves the main comparison.
# Run folders are named with RUN_DATE (default: today), fixed for the whole script, so a restart after
# midnight resumes the same folders instead of starting new ones:  RUN_DATE=20261211 bash scripts/run_dev.sh
RUN_DATE=${RUN_DATE:-$(date +%Y%m%d)}
PROMPT=v2   # = reader.prompt in configs/frozen.yaml
# iter_top10 (iterative dense baseline) was added after the 11 Dec run and read in a separate run the same day.
for setting in hop2_top10 rrf_top10 oracle closed_book iter_top10; do
    echo "== $setting: $(date)"
    $PY scripts/read.py --slice dev --setting "$setting" --run-id "${RUN_DATE}_dev_${setting}_${PROMPT}"
done

# Summaries for the report, all saved to results/dev_summary/ (per-question files stay in results/runs/).
OUT=results/dev_summary
R=results/runs
mkdir -p "$OUT"
echo "== evaluation: $(date)"
$PY scripts/evaluate.py retrieval --slice dev data/runs/bm25_dev.json data/runs/contriever_dev.json \
    data/runs/rrf_dev.json data/runs/iter_dev.json data/runs/hop2_dev.json > "$OUT/retrieval_table.txt"
$PY scripts/evaluate.py table $R/${RUN_DATE}_dev_{closed_book,rrf_top10,iter_top10,hop2_top10,oracle}_${PROMPT} \
    > "$OUT/reader_table.txt"
$PY scripts/evaluate.py compare $R/${RUN_DATE}_dev_rrf_top10_${PROMPT} $R/${RUN_DATE}_dev_hop2_top10_${PROMPT} \
    --out "$OUT/compare_rrf_vs_hop2.json" > "$OUT/compare_rrf_vs_hop2.txt"
$PY scripts/evaluate.py compare $R/${RUN_DATE}_dev_rrf_top10_${PROMPT} $R/${RUN_DATE}_dev_iter_top10_${PROMPT} \
    --out "$OUT/compare_rrf_vs_iter.json" > "$OUT/compare_rrf_vs_iter.txt"
$PY scripts/evaluate.py compare $R/${RUN_DATE}_dev_iter_top10_${PROMPT} $R/${RUN_DATE}_dev_hop2_top10_${PROMPT} \
    --out "$OUT/compare_iter_vs_hop2.json" > "$OUT/compare_iter_vs_hop2.txt"
for setting in hop2_top10 rrf_top10 oracle closed_book iter_top10; do
    $PY scripts/evaluate.py official $R/${RUN_DATE}_dev_${setting}_${PROMPT} > "$OUT/official_${setting}.txt"
done
cat "$OUT"/*.txt

echo "end: $(date)"
