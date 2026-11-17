"""Central configuration for the Week 3 pipeline.

All paths are derived from the repository root, and every location can be
overridden with an environment variable or a command-line option, so no script
has to be edited to run on another machine.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]           # repository root
WEEK3 = ROOT / "week3"
RAW_DIR = Path(os.environ.get("SEPHORA_RAW_DIR", ROOT / "data"))              # read-only inputs
PROCESSED_DIR = Path(os.environ.get("SEPHORA_PROCESSED_DIR", ROOT / "data_processed"))  # git-ignored outputs
RESULTS_DIR, TABLES_DIR, FIGURES_DIR = WEEK3 / "results", WEEK3 / "tables", WEEK3 / "figures"
LOG_DIR, DOCS_DIR = WEEK3 / "logs", WEEK3 / "docs"
WEEK2_TABLES = ROOT / "week2" / "tables"

SEED = 42
N_REVIEW_FILES = 5
PRODUCT_FILE = "product_info.csv"
ID_DTYPES = {"author_id": str, "product_id": str}   # identifiers are text, never numbers
TEXT_COLS = ["review_text", "review_title"]
COUNTER_COL = "Unnamed: 0"                          # per-file row counter, not an identifier
LABEL_COLS = ["skin_type", "skin_tone", "eye_color", "hair_color"]
