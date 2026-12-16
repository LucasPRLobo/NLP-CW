# 6CCSANLP Coursework - Title-Mention Links for Multi-Hop Open QA over a Pooled HotpotQA Corpus

**Project Summary**: We tackle the open-domain multi-hop QA task on the HotpotQA dataset with a retrieve-then-read method, combining evidence from multiple documents and providing only these as context to a large language model. On a pooled corpus of 509,315 paragraphs, hop-1 retrieval found both gold paragraphs for 92.0% of comparison questions on our tune slice, but only 48.0% of bridge questions. Hop-1 retrieval cannot fetch paragraphs related to a bridge entity that is not mentioned in the question. We provide a method that creates title-mention links and a cross-encoder reranking of the paragraphs linked from the hop-1 top 10, which requires no training and no LLM calls. This method increased exact match (EM) from 39.2 to 43.7 compared to an RRF approach, and by +3.0 against a tuned iterative dense baseline. These gains come mainly from correctly answering bridge questions that the other methods answered incorrectly.

## Team Members

- Jose Goncalves Alonso Pires - K23115639
- Lucas Perez Reis Lobo - K23075501

## Project Task

**Large Language Model based Open Question Answering**: In this coursework we develop and test an architecture for LLM-based open question answering on HotpotQA, retrieving from the pooled HotpotQA retrieval corpus. The system is scored with the official answer EM/F1 on the full Dev set (7,405 questions).

## Project Status

| Stage | What | Status |
|---|---|---|
| 0 | Environment setup, readings, project planning | Done |
| 1 | Pooled corpus, corpus statistics, frozen train slices | Done |
| 2 | Evaluation harness: gold files, prediction writer, answer and retrieval scorers | Done |
| 3 | Hop-1 retrieval (BM25, Contriever, RRF) | Done |
| 4 | Hop-2 retrieval (title-mention links + cross-encoder rerank), tuned on `tune` | Done |
| 5 | Reader (Llama-3.1-8B-Instruct 4-bit, prompt v2 selected on `tune`) | Done |
| 6 | Iterative dense second-hop baseline | Done |
| 7 | Final Dev run, once, frozen at commit `f801a6d` (11–12 Dec 2026) | Done |

## Requirements

**Hardware used**:

- RTX 4070 Laptop GPU (8 GB VRAM)
- 62 GB RAM
- Disk: about 8 GB for the environment and caches so far; the reader model adds about 16 GB (full-precision weights) or about 6 GB (pre-quantised 4-bit). Indices and cached results will add more.

**Software**:

- Conda
- Python 3.13
- NVIDIA driver with CUDA 12.4 support or newer

**Accounts**:

- Hugging Face account with access to `meta-llama/Llama-3.1-8B-Instruct` granted (request it on the model page)
- Mistral API key (optional; used only for small runs)

## Setup

1. Create and activate the environment:

   ```bash
   conda create -n nlp-cw python=3.13 -y
   conda activate nlp-cw
   ```

2. Install PyTorch from the CUDA index first, then the remaining packages:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```

   `requirements.lock` pins the exact versions we used (torch 2.6.0+cu124, transformers 5.24.0, bitsandbytes 0.50.2, faiss-cpu 1.16.0). To reproduce our environment exactly, install torch as above and then run `pip install -r requirements.lock`.

## Secrets and Environment Variables

Create a `.env` file in the repository root:

```
MISTRAL_API_KEY=
HF_TOKEN=
```

- `HF_TOKEN`: a Hugging Face "Read" token (Settings → Access Tokens).
- `MISTRAL_API_KEY`: only needed for the API runs.
- `HF_HOME` (optional): where the Hugging Face cache lives, if not `~/.cache/huggingface` (for example on a bigger disk). The scripts load `.env` before any model is loaded, so they use the same cache as the notebooks.
- Notebooks load these with `from dotenv import load_dotenv; load_dotenv()`; the scripts load `.env` automatically (`scripts/_bootstrap.py`).
- `.env` is git-ignored. Keys never go in notebooks or code.

## Check the Setup

Run `notebooks/00_setup/00_setup.ipynb`. A working setup shows:

- `torch.cuda.is_available()` is `True` and the GPU name is printed
- the torch, transformers, bitsandbytes and faiss versions
- your Hugging Face username
- `config.json` for Llama-3.1-8B-Instruct downloads without a 403 error

## Repository Layout

```
scripts/             the frozen pipeline as command-line scripts (see How to Run)
configs/frozen.yaml  every fixed setting and pinned model revision
common/              paths and data loading shared by the scripts
retrieval/           BM25 (sparse.py), Contriever (dense.py), RRF (fusion.py), title graph (graph.py), hop 2 (hop2.py),
                     iterative dense second-hop baseline (iterative.py)
reader/              Llama-3.1-8B-Instruct 4-bit reader; prompts in prompts/
embqa/               EmbQA-lite components (analysis only, not in the final system)
notebooks/           development and analysis notebooks, numbered by stage (00_setup, 01_data, 02_eval_harness, ...)
eval/                official HotpotQA scorer (unmodified) + evaluation.py (our scoring functions)
prompts/             reader prompt templates (v1, v2; v2 is the final one)
data/                corpus, indices and retrieval runs (local, git-ignored; rebuilt by the scripts, see How to Run)
results/             computed statistics, gold files, retrieval results, reader runs (runs/), Dev summaries (dev_summary/) and error analysis (analysis/)
splits/              frozen train-question slices (IDs) + manifest
report/              LaTeX source of the report (main.tex, custom.bib; compiled on Overleaf with the ACL style files)
requirements.txt     direct dependencies
requirements.lock    exact versions used
```

**Workflow**: we developed, tested and analysed in notebooks, then moved the frozen pipeline into `scripts/`. Each script was checked against the saved notebook outputs (see Reproducing Results).

## Data Rules

- **Corpus**: the context paragraphs of the HF `hotpotqa/hotpot_qa` distractor configuration (train + validation), deduplicated on (title, text). Only document text and metadata are indexed.
- **Dev set**: used for final evaluation only. All development, tuning and method selection use frozen slices of the train split.

## Data

**Pooled corpus** (`data/corpus/pooled_corpus.parquet`, columns `pid, title, sentence_list, text`):

| Step | Paragraphs |
|---|---|
| Raw context paragraphs (train 899,667 + validation 73,700) | 973,367 |
| After dedup within each split (483,696 + 66,635) | 550,331 |
| Validation paragraphs already in train | 41,016 |
| **Pooled corpus** | **509,315** (507,494 unique titles) |

- `pid` = first 16 hex characters of `sha1(title + "\x1f" + text)`, stable across runs.
- 1,821 titles have two versions that differ only by a non-breaking space; retrieval and scoring count one slot per title.
- Every gold title of train and validation is in the corpus. 23 supporting facts (22 train questions, 1 validation) point past the end of their paragraph; these are annotation errors in HotpotQA.

**Frozen slices** (`splits/`, from hard train questions, 80% bridge / 20% comparison like Dev, seed 27; the 4 hard questions with invalid supporting facts are excluded):

| Slice | Questions | Use |
|---|---|---|
| `pilot` | 200 | quick checks and debugging |
| `tune` | 1,000 | tuning and method selection |
| `probe_train` | 10,000 | training the gate probe |
| `reserve` | 4,457 | held back |

## How to Run

The frozen pipeline runs from `scripts/` (settings in `configs/frozen.yaml`). Activate the environment and run from the repository root. Each step reads the previous step's outputs. `data/` is not in git, so a fresh clone starts at step 1.

| Step | Command | Writes | Time (RTX 4070 laptop) |
|---|---|---|---|
| 1. corpus | `python scripts/build_corpus.py` | `data/corpus/pooled_corpus.parquet` | a few min |
| 2. slices | `python scripts/make_slices.py` (already committed; re-running gives identical files) | `splits/` | <1 min |
| 3. indices | `python scripts/build_indices.py --bm25 --graph --contriever` | `data/indices/bm25/`, `data/graph/`, `data/embeddings/contriever/` | BM25 and graph a few min each; Contriever long (GPU) |
| 4. gold files | `python scripts/make_gold.py --slice pilot tune dev` | `results/gold/` | <1 min |
| 5. hop 1 | `python scripts/retrieve.py --slice dev` | `data/runs/{bm25,contriever,rrf}_dev.json` | a few min |
| 6. hop 2 | `python scripts/hop2.py --slice dev` | `data/runs/hop2_dev.json`, `results/retrieval/hop2_dev*.{json,csv}` | ~10 min (GPU) |
| 6b. baseline (optional) | `python scripts/iterative.py --slice tune` (sweep), then `--slice dev --beams 1 --m 9` | `data/runs/iter_<slice>.json`, `results/retrieval/iterative_<slice>.json` | a few min (GPU for query encoding) |
| 7. reader | `python scripts/read.py --slice dev --setting hop2_top10 rrf_top10 iter_top10 closed_book oracle` (`iter_top10` needs step 6b) | `results/runs/<date>_dev_<setting>_v2/` | ~2.5 h per setting (GPU) |
| 8. evaluation | `python scripts/evaluate.py table results/runs/*_dev_*` and `python scripts/evaluate.py compare <rrf run> <hop2 run>` | printed / `--out` JSON | seconds |
| 9. error analysis | `python scripts/analyse_dev.py` (reads the saved Dev runs in `results/`; no GPU or `data/` needed) | `results/analysis/dev_error_analysis.json` | seconds |

Notes:

- `bash scripts/run_dev.sh` runs steps 4 to 8 on Dev in one go (after steps 1 to 3) and writes the summaries to `results/dev_summary/`.
- Only one GPU job at a time on 8 GB: the reader takes about 6.6 GB and hop 2 about 1.7 GB.
- `read.py` saves answers as it goes. If a run stops, rerun the same command (add `--run-id <folder>` if the date has changed) and it continues.
- Every script takes `--help`. Use `--runs-dir` / `--out-dir` to write somewhere else, for example to compare with saved outputs.
- Development and analysis notebooks (`notebooks/`) hold the exploration, sweeps and ablations: corpus statistics (`01_corpus_statistics`), evaluation-harness tests (`02_eval_harness`), reader error analysis (`04_error_analysis`), edge recall (`05_edge_recall`), the hop-2 sweep, chain pairs and routing (`05_hop2_rerank`), and EmbQA (`06_embqa_lite`). They read the same files the scripts write.

## Evaluation

Answers are scored with the official `eval/hotpot_evaluate_v1.py` (unmodified, from [hotpotqa/hotpot](https://github.com/hotpotqa/hotpot)). `eval/evaluation.py` wraps it:

| Function | Does |
|---|---|
| `gold_converter` | HF rows → the official gold format, for any list of question IDs |
| `write_predictions` | checks coverage and types, writes the official `{"answer": ..., "sp": ...}` file |
| `run_official_eval` | runs the official script and returns its metrics |
| `score_answers` | per-question EM/F1 using the official functions, averaged overall and per question type |
| `score_retrieval` | both-gold / any-gold recall@k and mean gold paragraphs in the top k, by title, overall and per type |

Use it from a notebook in the repo:

```python
import sys
sys.path.insert(0, str(ROOT))   # ROOT = repository root
from eval.evaluation import write_predictions, score_answers, score_retrieval
```

A gold file must contain exactly the questions being scored: the official script divides by the number of gold entries and scores missing predictions as 0.

## Reproducing Results

The scripts were checked against the outputs the notebooks saved (11 Dec 2026, before any Dev run):

| Check | Result |
|---|---|
| `make_slices.py` vs `splits/` | all 5 files byte-identical |
| `build_corpus.py` vs `pooled_corpus.parquet` and `corpus_stats.json` | identical (509,315 rows, same order and pids) |
| `build_indices.py --graph` vs `data/graph/` | all link and inlink arrays identical |
| `build_indices.py --bm25` vs `data/indices/bm25/` | same vocabulary (token ids are numbered differently between processes); BM25 runs on pilot and tune identical |
| `retrieve.py` (pilot, tune) vs `data/runs/{bm25,contriever,rrf}_*.json` | all 6 runs byte-identical |
| `hop2.py --slice tune` vs `05_hop2_rerank` | same metrics (both@10 56.8 → 70.9; bridge 65.5; comparison 92.5). 22 of 1,000 lists differ in one slot: the same title, whose two versions differ only by a non-breaking space. The notebook picked between them in set order, which changes between Python processes. The script picks in sorted order and gives byte-identical output across hash seeds |
| `read.py` (pilot, first 20, `rrf_top10`, v2) vs `20261129_pilot_rrf_top10_v2` | 20/20 answers identical |
| `evaluate.py compare` on the tune runs | +6.3 EM [4.0, 8.6], 100 gained / 37 lost, McNemar p = 7e-8, as reported before |
| `evaluate.py official` | the official script agrees with our scorer (45.0 EM / 58.1 F1 on tune hop2) |

To reproduce the Dev results from scratch, run steps 1 to 8 of How to Run.

## Submission Contents

The zip contains this README, the code (`scripts/`, `retrieval/`, `reader/`, `eval/`, `common/`, `embqa/`, `configs/`, `prompts/`, `notebooks/`), `splits/`, `requirements.txt` / `requirements.lock`, `results/`, and:

- `dev_predictions.json`: Dev predictions of the final system (hop 2, top 10, prompt v2) in the official HotpotQA format (`{"answer": {id: string}, "sp": {id: []}}`, 7,405 questions; supporting facts are not predicted, so `sp` lists are empty). It is a copy of `results/runs/20261211_dev_hop2_top10_v2/predictions.json`.
- `AI_USE_LOG.md`: the AI use statement, with example prompts.

Predictions for the other settings (closed book, RRF, iterative dense, oracle) are in `results/runs/20261211_dev_<setting>_v2/`. `data/` is not included (several GB); How to Run rebuilds it.

## AI Use Statement

See `AI_USE_LOG.md`.
