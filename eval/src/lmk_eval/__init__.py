"""lmk-eval: typing-simulation harness for the lmk predictive keyboard."""

from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = EVAL_DIR.parent
CORPUS_DIR = EVAL_DIR / "corpus"
RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_LAYOUT = REPO_DIR / "shared" / "layout.json"
