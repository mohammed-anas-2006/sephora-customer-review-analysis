"""Shared helpers: logging, raw-file discovery, checksums, JSON output."""
import hashlib
import json
import logging
import sys
from pathlib import Path

import config


def setup_logging(name: str) -> logging.Logger:
    """Log to console and to week3/logs/<name>.log (overwritten each run)."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    for h in (logging.FileHandler(config.LOG_DIR / f"{name}.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def find_raw_files(raw_dir: Path):
    """Return (sorted review files, product file). Fails loudly if anything is missing.

    Review files are matched by the substring 'reviews_' so that browser-added
    suffixes such as '_1' do not matter.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data folder not found: {raw_dir}")
    reviews = sorted(p for p in raw_dir.glob("*.csv") if "reviews_" in p.name)
    product = raw_dir / config.PRODUCT_FILE
    if len(reviews) != config.N_REVIEW_FILES or not product.exists():
        raise FileNotFoundError(
            f"Expected {config.N_REVIEW_FILES} review files and {config.PRODUCT_FILE} in {raw_dir}; "
            f"found {len(reviews)} review files, product file present: {product.exists()}")
    return reviews, product


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------------
# Pipeline context and loading (added for the full pipeline, steps 02-11)
# ---------------------------------------------------------------------------------
import importlib.util
import time

import numpy as np
import pandas as pd

PROVENANCE_COLS = ["row_id", "source_file", "source_row"]
RAW_KEY_COLS = ["author_id", "rating", "is_recommended", "helpfulness", "total_feedback_count",
                "total_neg_feedback_count", "total_pos_feedback_count", "submission_time", "review_text",
                "review_title", "skin_tone", "eye_color", "skin_type", "hair_color", "product_id",
                "product_name", "brand_name", "price_usd"]      # the 18 raw columns except the row counter


def load_reviews(review_files) -> pd.DataFrame:
    """Read all review files (raw, unmodified) and add provenance columns.

    row_id follows the sorted file-name order; (source_file, source_row) points back to the
    exact line of the raw file, so every processed row can be traced to its origin.
    """
    parts = []
    for p in review_files:
        d = pd.read_csv(p, dtype=config.ID_DTYPES, low_memory=False)
        d.insert(0, "source_row", np.arange(len(d)))
        d.insert(0, "source_file", p.name)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def log_op(ctx, step, operation, affected, before, after, note=""):
    """Append one entry to the cleaning log (written to week3/tables/w3_cleaning_log.csv)."""
    ctx["ops"].append({"step": step, "operation": operation, "records_affected": int(affected),
                       "rows_before": int(before), "rows_after": int(after), "note": note})
    ctx["log"].info("[%s] %s | affected=%s rows %s -> %s", step, operation, f"{affected:,}", f"{before:,}", f"{after:,}")


STEP_FILES = {1: "01_data_inspection", 2: "02_missing_value_analysis", 3: "03_missing_value_handling", 4: "04_duplicate_detection",
              5: "05_outlier_detection", 6: "06_data_standardization", 7: "07_text_preprocessing",
              8: "08_feature_engineering", 9: "09_data_validation", 11: "11_quality_dashboard"}


def load_step(num: int):
    path = Path(__file__).resolve().parent / f"{STEP_FILES[num]}.py"
    spec = importlib.util.spec_from_file_location(f"step{num:02d}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def new_context(raw_dir, logger):
    reviews, product = find_raw_files(raw_dir)
    ctx = {"raw_dir": Path(raw_dir), "log": logger, "ops": [], "stats": {}, "timing": {}}
    ctx["review_files"], ctx["product_file"] = reviews, product
    t = time.time()
    ctx["df"] = load_reviews(reviews)
    ctx["prod"] = pd.read_csv(product)
    ctx["n_input"] = len(ctx["df"])
    logger.info("loaded %s review rows and %s catalogue rows (%.1fs)", f"{ctx['n_input']:,}", f"{len(ctx['prod']):,}", time.time() - t)
    return ctx


def run_steps(ctx, steps):
    for n in steps:
        t = time.time()
        ctx["log"].info("=== STEP %02d: %s ===", n, STEP_FILES[n])
        load_step(n).run(ctx)
        ctx["timing"][STEP_FILES[n]] = round(time.time() - t, 1)


ORDER = [2, 3, 4, 5, 6, 7, 8, 11, 9]      # execution order (11 = figures/dashboard, needs no validation; 9 validates everything)


def run_standalone(step: int, raw_dir=None):
    """Run one step together with the steps it depends on (everything earlier in ORDER)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(raw_dir or config.RAW_DIR))
    a = ap.parse_args()
    logger = setup_logging(STEP_FILES[step])
    ctx = new_context(Path(a.raw_dir), logger)
    run_steps(ctx, ORDER[: ORDER.index(step) + 1])
    return ctx
