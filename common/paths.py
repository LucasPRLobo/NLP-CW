"""Repository paths shared by the scripts (same layout the notebooks use)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "corpus" / "pooled_corpus.parquet"
CORPUS_STATS_PATH = DATA_DIR / "corpus" / "corpus_stats.json"
RUNS_DIR = DATA_DIR / "runs"                       # retrieval runs: {qid: [pids]}
BM25_DIR = DATA_DIR / "indices" / "bm25"
EMB_DIR = DATA_DIR / "embeddings" / "contriever"
GRAPH_DATA_DIR = DATA_DIR / "graph"

SPLITS_DIR = ROOT / "splits"
CONFIG_PATH = ROOT / "configs" / "frozen.yaml"

RESULTS_DIR = ROOT / "results"
GOLD_DIR = RESULTS_DIR / "gold"
RESULTS_RUNS_DIR = RESULTS_DIR / "runs"            # reader runs: predictions, per-question scores, metrics
RETRIEVAL_RESULTS_DIR = RESULTS_DIR / "retrieval"  # retrieval metrics written by the scripts
GRAPH_RESULTS_DIR = RESULTS_DIR / "graph"
