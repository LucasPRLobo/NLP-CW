"""Run before anything else in a script: make the repository packages (common, retrieval, reader, eval)
importable, and load .env (HF_TOKEN, and HF_HOME if the Hugging Face cache is not in the default place)
before any Hugging Face library is imported."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
