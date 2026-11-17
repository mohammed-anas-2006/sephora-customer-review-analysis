"""STEP 01 - Raw data verification and re-computation of earlier findings.

Purpose
-------
1. Prove the raw files are the ones analysed in Week 1/2 (SHA-256 against the
   Week 2 checksum table) and record a manifest so the validation step can later
   prove they were not modified.
2. Re-compute, from the raw CSVs only, every statistic quoted in the Week 1 and
   Week 2 reports that the Week 3 cleaning depends on, and compare each with the
   previously reported value.
3. Run a few additional checks (whitespace, case variants, value ranges) that
   earlier weeks did not report.

This script is READ-ONLY with respect to the raw data. Nothing is cleaned here.

Usage:  python week3/code/01_data_inspection.py [--raw-dir PATH]
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from common import find_raw_files, setup_logging, sha256_file, write_json

log = setup_logging("01_data_inspection")

# ---------------------------------------------------------------------------
# Values quoted in the earlier reports (source noted). They are only the
# *claims to be checked*; none of them is reused as a result.
# ---------------------------------------------------------------------------
W1, W2 = "Week 1 report", "Week 2 report"
CLAIMS = [
    # key, description, previous value, source, tolerance
    ("n_reviews", "Review rows (5 files)", 1094411, W1 + "/" + W2, 0),
    ("n_products_reviewed", "Distinct product_id in reviews", 2351, W1, 0),
    ("n_brands_reviewed", "Distinct brand_name in reviews", 142, W1, 0),
    ("n_authors", "Distinct author_id", 503216, W1, 0),
    ("n_catalogue_products", "Rows in product_info.csv", 8494, W1, 0),
    ("n_catalogue_brands", "Distinct brands in catalogue", 304, W2, 0),
    ("catalogue_without_reviews", "Catalogue products with no review", 6143, W2, 0),
    ("review_products_not_in_catalogue", "Review product_id absent from catalogue", 0, W1, 0),
    ("catalogue_reviews_listed", "Sum of catalogue 'reviews' for reviewed products", 1090564, W2, 0),
    ("rating_1", "1-star reviews", 61223, W1, 0), ("rating_2", "2-star reviews", 53032, W1, 0),
    ("rating_3", "3-star reviews", 81816, W1, 0), ("rating_4", "4-star reviews", 199389, W1, 0),
    ("rating_5", "5-star reviews", 698951, W1, 0),
    ("rating_mean", "Mean rating", 4.2992, W2, 0.00005),
    ("rec_yes", "is_recommended = 1", 778160, W1, 0), ("rec_no", "is_recommended = 0", 148263, W1, 0),
    ("rec_missing", "is_recommended missing", 167988, W1, 0),
    ("rec_missing_pct", "is_recommended missing (%)", 15.35, W2 + " (Week 1 text says 15.4% in places)", 0.005),
    ("miss_review_text", "review_text missing", 1444, W1, 0),
    ("miss_review_title", "review_title missing", 310654, W1, 0),
    ("miss_hair_color", "hair_color missing", 226768, W1, 0),
    ("miss_eye_color", "eye_color missing", 209628, W1, 0),
    ("miss_skin_tone", "skin_tone missing", 170539, W1, 0),
    ("miss_skin_type", "skin_type missing", 111557, W1, 0),
    ("miss_helpfulness", "helpfulness missing", 561592, W1, 0),
    ("zero_vote_reviews", "Reviews with total_feedback_count = 0", 561592, W2 + " (51.3%)", 0),
    ("exact_duplicates", "Exact duplicate rows (ignoring row counter), extra copies", 224, W1 + "/" + W2, 0),
    ("author_product_repeats", "Rows repeating an earlier author+product pair", 5525, W2, 0),
    ("placeholder_rows", "Rows with non-numeric author_id", 64, W2, 0),
    ("placeholder_distinct", "Distinct non-numeric author_id values", 21, W2, 0),
    ("placeholder_ordergen", "Placeholder rows starting 'orderGen'", 60, W2, 0),
    ("placeholder_dummyuser", "Placeholder rows equal to 'dummyUser'", 4, W2, 0),
    ("eye_Grey", "eye_color == 'Grey'", 4859, W2, 0), ("eye_gray", "eye_color == 'gray'", 621, W2, 0),
    ("hair_brown", "hair_color == 'brown'", 403099, W2, 0),
    ("hair_brunette", "hair_color == 'brunette'", 10541, W2, 0),
    ("tone_notSureST", "skin_tone == 'notSureST'", 70, W2, 0),
    ("tone_ebony", "skin_tone == 'ebony'", 3, W2, 0),
    ("names_shared_by_ids", "Product names shared by >1 product_id", 17, W2, 0),
    ("products_lt10_reviews", "Products with < 10 reviews", 229, W2, 0),
    ("reviews_per_product_median", "Median reviews per product", 164, W1, 0),
    ("reviews_per_product_max", "Max reviews per product", 16138, W1, 0),
    ("counter_repeated_values", "Rows minus distinct 'Unnamed: 0' values", 492281, W1 + "/" + W2, 0),
]


def load_review_files(review_files):
    """Read each review file once; keep a compact (text-free) frame plus a row hash.

    The row hash covers every column except the per-file row counter, so it is
    the exact-duplicate key. Text columns are reduced to flags/lengths to keep
    memory low (the machine this was developed on has ~3 GB RAM).
    """
    parts, schemas = [], set()
    for path in review_files:
        t0 = time.time()
        d = pd.read_csv(path, dtype=config.ID_DTYPES, low_memory=False)
        schemas.add(tuple(d.columns))
        h = pd.util.hash_pandas_object(d.drop(columns=config.COUNTER_COL), index=False).to_numpy()
        txt = d["review_text"]
        stripped = txt.fillna("").str.strip()
        part = d.drop(columns=config.TEXT_COLS).copy()
        part["text_missing"] = txt.isna().to_numpy()
        part["text_empty_string"] = (txt.notna() & stripped.eq("")).to_numpy()
        part["title_missing"] = d["review_title"].isna().to_numpy()
        part["file"] = path.name
        part["src_row"] = np.arange(len(d))
        part["row_hash"] = h
        log.info("read %-26s rows=%9d cols=%d (%.1fs)", path.name, len(d), d.shape[1], time.time() - t0)
        parts.append(part)
        del d, txt, stripped
        gc.collect()
    return pd.concat(parts, ignore_index=True), schemas


def verify_exact_duplicates(df, review_files):
    """Second, hash-free pass: re-read only the rows flagged by the hash and
    compare them value by value, so a hash collision cannot inflate the count."""
    flagged = df.loc[df.row_hash.duplicated(keep=False), ["file", "src_row"]]
    frames = []
    for path in review_files:
        want = set(flagged.loc[flagged.file == path.name, "src_row"])
        if not want:
            continue
        start = 0
        for chunk in pd.read_csv(path, dtype=config.ID_DTYPES, chunksize=100_000, low_memory=False):
            idx = np.arange(start, start + len(chunk))
            keep = np.fromiter((i in want for i in idx), dtype=bool, count=len(idx))
            if keep.any():
                c = chunk[keep].copy()
                c["file"], c["src_row"] = path.name, idx[keep]
                frames.append(c)
            start += len(chunk)
    rows = pd.concat(frames, ignore_index=True)
    cols = [c for c in rows.columns if c not in (config.COUNTER_COL, "file", "src_row")]
    extra = int(rows.duplicated(subset=cols, keep="first").sum())
    groups = int(rows.drop_duplicates(subset=cols).shape[0])
    return extra, groups, len(rows)


def main(raw_dir: Path) -> int:
    review_files, product_file = find_raw_files(raw_dir)
    R = {"raw_dir": str(raw_dir)}

    # ---- 1. integrity: checksums vs Week 2 -------------------------------------------
    t00 = config.WEEK2_TABLES / "t00_file_checksums.csv"
    known = pd.read_csv(t00).set_index("sha256")["file"].to_dict() if t00.exists() else {}
    manifest = []
    for p in review_files + [product_file]:
        digest = sha256_file(p)
        manifest.append({"file": p.name, "bytes": p.stat().st_size, "sha256": digest,
                         "week2_name": known.get(digest, ""), "matches_week2": digest in known})
        log.info("sha256 %-26s %s %s", p.name, digest[:12], "MATCH" if digest in known else "NO MATCH / NOT CHECKED")
    mf = pd.DataFrame(manifest)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    mf.to_csv(config.TABLES_DIR / "w3_t00_raw_manifest.csv", index=False)
    write_json(manifest, config.RESULTS_DIR / "raw_manifest.json")   # used later to prove raw files are unchanged
    R["checksums_all_match_week2"] = bool(known) and bool(mf.matches_week2.all())

    # ---- 2. load ---------------------------------------------------------------------
    df, schemas = load_review_files(review_files)
    prod = pd.read_csv(product_file)
    R["same_schema_all_review_files"] = len(schemas) == 1
    R["review_columns"] = list(next(iter(schemas)))
    R["per_file_rows"] = df.groupby("file").size().to_dict()
    N = len(df)
    log.info("combined review rows: %d", N)

    # ---- 3. recompute --------------------------------------------------------------
    v = {"n_reviews": N}
    v["n_products_reviewed"] = int(df.product_id.nunique())
    v["n_brands_reviewed"] = int(df.brand_name.nunique())
    v["n_authors"] = int(df.author_id.nunique())
    v["n_catalogue_products"] = len(prod)
    v["n_catalogue_brands"] = int(prod.brand_name.nunique())
    v["catalogue_without_reviews"] = int((~prod.product_id.isin(df.product_id.unique())).sum())
    v["review_products_not_in_catalogue"] = int((~pd.Index(df.product_id.unique()).isin(prod.product_id)).sum())
    cat_rev = prod.set_index("product_id")["reviews"]
    v["catalogue_reviews_listed"] = int(cat_rev.reindex(df.product_id.unique()).sum())
    for r, n in df.rating.value_counts().items():
        v[f"rating_{int(r)}"] = int(n)
    v["rating_mean"] = round(float(df.rating.mean()), 4)
    rc = df.is_recommended
    v["rec_yes"], v["rec_no"] = int((rc == 1).sum()), int((rc == 0).sum())
    v["rec_missing"] = int(rc.isna().sum())
    v["rec_missing_pct"] = round(100 * v["rec_missing"] / N, 2)
    v["miss_review_text"] = int(df.text_missing.sum())
    v["miss_review_title"] = int(df.title_missing.sum())
    for c in ("hair_color", "eye_color", "skin_tone", "skin_type", "helpfulness"):
        v[f"miss_{c}"] = int(df[c].isna().sum())
    v["zero_vote_reviews"] = int((df.total_feedback_count == 0).sum())

    # duplicates: hash pass + independent value-by-value verification
    dup_extra = df.row_hash.duplicated(keep="first")
    dup_any = df.row_hash.duplicated(keep=False)
    v["exact_duplicates"] = int(dup_extra.sum())
    extra_v, groups_v, rows_v = verify_exact_duplicates(df, review_files)
    R["duplicate_verification"] = {"hash_extra_copies": v["exact_duplicates"], "value_compare_extra_copies": extra_v,
                                   "hash_groups": int(df.loc[dup_any, "row_hash"].nunique()), "value_compare_groups": groups_v,
                                   "rows_in_duplicate_groups": int(dup_any.sum()), "rows_reread": rows_v,
                                   "hash_equals_value_compare": extra_v == v["exact_duplicates"]}
    g = df[dup_any].groupby("row_hash").agg(size=("file", "size"), n_files=("file", "nunique"),
                                              n_counters=(config.COUNTER_COL, "nunique"))
    R["duplicate_structure"] = {"group_size_counts": g["size"].value_counts().to_dict(),
                                "groups_within_one_file": int((g.n_files == 1).sum()),
                                "groups_across_files": int((g.n_files > 1).sum()),
                                "groups_sharing_same_row_counter": int((g.n_counters == 1).sum())}

    # author+product repeats and how they overlap with duplicates / placeholders
    placeholder = ~df.author_id.str.fullmatch(r"\d+").fillna(False)
    repeat = df.duplicated(subset=["author_id", "product_id"], keep="first")
    v["author_product_repeats"] = int(repeat.sum())
    R["repeat_decomposition"] = {
        "repeats_total": int(repeat.sum()),
        "of_which_exact_duplicate_rows": int((repeat & dup_extra).sum()),
        "of_which_placeholder_author": int((repeat & placeholder).sum()),
        "of_which_both": int((repeat & dup_extra & placeholder).sum()),
        "genuine_repeat_reviews_neither": int((repeat & ~dup_extra & ~placeholder).sum()),
        "authors_with_repeats": int(df.loc[repeat, "author_id"].nunique())}

    pid = df.loc[placeholder, "author_id"]
    v["placeholder_rows"] = int(placeholder.sum())
    v["placeholder_distinct"] = int(pid.nunique())
    v["placeholder_ordergen"] = int(pid.str.startswith("orderGen").sum())
    v["placeholder_dummyuser"] = int((pid == "dummyUser").sum())
    R["placeholder_examples"] = pid.value_counts().head(5).to_dict()

    v["eye_Grey"], v["eye_gray"] = int((df.eye_color == "Grey").sum()), int((df.eye_color == "gray").sum())
    v["hair_brown"], v["hair_brunette"] = int((df.hair_color == "brown").sum()), int((df.hair_color == "brunette").sum())
    v["tone_notSureST"], v["tone_ebony"] = int((df.skin_tone == "notSureST").sum()), int((df.skin_tone == "ebony").sum())
    v["names_shared_by_ids"] = int((df.groupby("product_name").product_id.nunique() > 1).sum())
    per_prod = df.groupby("product_id").size()
    v["products_lt10_reviews"] = int((per_prod < 10).sum())
    v["reviews_per_product_median"] = float(per_prod.median())
    v["reviews_per_product_max"] = int(per_prod.max())
    v["counter_repeated_values"] = int(N - df[config.COUNTER_COL].nunique())

    # ---- 4. comparison table -----------------------------------------------------------
    rows = []
    for key, desc, prev, src, tol in CLAIMS:
        new = v[key]
        ok = abs(float(new) - float(prev)) <= tol
        rows.append({"metric": desc, "key": key, "previously_reported": prev, "source": src,
                     "recomputed": new, "status": "MATCH" if ok else "DIFFERS"})
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(config.TABLES_DIR / "w3_t01_verification_vs_previous.csv", index=False)
    log.info("verification: %d MATCH, %d DIFFERS", (cmp_df.status == "MATCH").sum(), (cmp_df.status == "DIFFERS").sum())
    for r in cmp_df[cmp_df.status == "DIFFERS"].itertuples():
        log.warning("DIFFERS: %s previous=%s recomputed=%s", r.metric, r.previously_reported, r.recomputed)

    # ---- 5. structural checks used by later steps -------------------------------------
    dt = pd.to_datetime(df.submission_time, format="%Y-%m-%d", errors="coerce")
    R["date_unparseable"] = int(dt.isna().sum())
    R["date_min"], R["date_max"] = str(dt.min().date()), str(dt.max().date())
    year = dt.dt.year
    by_year = pd.DataFrame({"reviews": year.value_counts().sort_index(),
                            "rec_missing": df.is_recommended.isna().groupby(year).sum()})
    by_year["rec_missing_pct"] = (100 * by_year.rec_missing / by_year.reviews).round(2)
    by_year.to_csv(config.TABLES_DIR / "w3_t02_recommendation_missing_by_year.csv")
    R["rec_missing_by_year_pct"] = by_year.rec_missing_pct.to_dict()

    nv = df.total_feedback_count == 0
    R["helpfulness_vs_votes"] = {
        "missing_helpfulness_and_zero_votes": int((df.helpfulness.isna() & nv).sum()),
        "missing_helpfulness_but_votes_positive": int((df.helpfulness.isna() & ~nv).sum()),
        "helpfulness_present_but_zero_votes": int((df.helpfulness.notna() & nv).sum()),
        "helpfulness_outside_0_1": int(((df.helpfulness < 0) | (df.helpfulness > 1)).sum()),
        "total_ne_pos_plus_neg": int((df.total_feedback_count != df.total_pos_feedback_count + df.total_neg_feedback_count).sum())}
    R["invalid_values"] = {
        "rating_outside_1_5_or_non_integer": int((~df.rating.isin([1, 2, 3, 4, 5])).sum()),
        "price_usd_le_0_or_missing": int((~(df.price_usd > 0)).sum()),
        "negative_vote_counts": int((df[["total_feedback_count", "total_pos_feedback_count", "total_neg_feedback_count"]] < 0).any(axis=1).sum()),
        "is_recommended_not_0_1_or_missing": int((~df.is_recommended.isin([0, 1]) & df.is_recommended.notna()).sum()),
        "review_text_empty_string": int(df.text_empty_string.sum()),
        "dates_in_future": int((dt > pd.Timestamp("2026-11-14")).sum())}

    # new checks: whitespace and case variants in categorical-like columns
    ws = {}
    for c in config.LABEL_COLS + ["brand_name", "product_name"]:
        s = df[c].dropna().astype(str)
        ws[c] = {"leading_trailing_space": int((s != s.str.strip()).sum()),
                 "double_internal_space": int(s.str.contains(r"\s{2,}", regex=True).sum()),
                 "distinct_raw": int(s.nunique()),
                 "distinct_casefold_strip": int(s.str.strip().str.casefold().nunique())}
    R["whitespace_case_checks"] = ws

    dom = []
    for c in config.LABEL_COLS:
        for lab, n in df[c].value_counts(dropna=False).items():
            dom.append({"column": c, "label": "<missing>" if pd.isna(lab) else lab, "reviews": int(n), "pct": round(100 * n / N, 3)})
    pd.DataFrame(dom).to_csv(config.TABLES_DIR / "w3_t03_label_domains.csv", index=False)

    R["values"] = v
    R["comparison_summary"] = {"match": int((cmp_df.status == "MATCH").sum()), "differs": int((cmp_df.status == "DIFFERS").sum())}
    write_json(R, config.RESULTS_DIR / "01_data_inspection.json")
    log.info("results written to %s", config.RESULTS_DIR / "01_data_inspection.json")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", default=str(config.RAW_DIR), help="folder holding the six raw CSV files")
    a = ap.parse_args()
    try:
        sys.exit(main(Path(a.raw_dir)))
    except FileNotFoundError as e:
        log.error("%s", e)
        sys.exit(2)
