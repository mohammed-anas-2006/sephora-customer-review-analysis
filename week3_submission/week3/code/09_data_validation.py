"""STEP 09 - Automated validation of the processed data and of the pipeline itself.

The checks read the WRITTEN files (not the in-memory frame) and compare them with the raw CSVs, so they test what
a reader of the processed data would actually receive. Statuses:
  PASS        the check ran and the condition holds.
  FAIL        the check ran and the condition is violated (the runner exits with an error).
  WARNING     the check ran; the data are valid but carry a limitation that analysts must know about.
  NOT TESTED  the check was not (or could not be) run here; the reason is stated.
"""
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

import config
from common import RAW_KEY_COLS, load_step, sha256_file, write_json

NEG_RE = r"\b(?:no|not|nor|never|none|nobody|nothing|nowhere|neither|cannot|without)\b"
REQUIRED = ["row_id", "source_file", "source_row", "author_id", "rating", "is_recommended", "helpfulness", "total_feedback_count", "submission_time",
            "review_text", "review_title", "skin_tone", "eye_color", "skin_type", "hair_color", "product_id", "product_name", "brand_name", "price_usd",
            "review_date", "recommendation_recorded", "has_votes", "has_text", "reviewer_placeholder_flag", "repeat_author_product_flag",
            "eye_color_std", "hair_color_std", "skin_tone_std", "review_text_norm", "review_text_tokens", "review_length", "word_count",
            "review_year", "review_month", "rating_group", "unique_review_flag", "text_model_eligible"]


def run(ctx):
    res = []
    out_rev = config.PROCESSED_DIR / "reviews_clean.parquet"
    out_prod = config.PROCESSED_DIR / "products_clean.csv"
    S = ctx["stats"]
    n_out, n_in = ctx["n_output"], ctx["n_input"]

    def rec(cid, name, status, detail):
        res.append({"id": cid, "check": name, "status": status, "detail": detail})
        ctx["log"].info("%s %-10s %s | %s", cid, status, name, detail)

    # ---- V01 / V02 files exist and load -------------------------------------------------------------------------
    needed = [out_rev, out_prod, config.TABLES_DIR / "w3_duplicate_audit_removed_rows.csv", config.TABLES_DIR / "w3_cleaning_log.csv",
              config.TABLES_DIR / "w3_t13_feature_catalogue.csv", config.RESULTS_DIR / "04_duplicate_detection.json", config.RESULTS_DIR / "raw_manifest.json"]
    figs = sorted(config.FIGURES_DIR.glob("w3_fig*.png"))
    missing = [p.name for p in needed if not p.exists()]
    rec("V01", "Output files exist", "PASS" if not missing and len(figs) >= 7 else "FAIL",
        f"{len(needed) - len(missing)}/{len(needed)} data/table/result files present; {len(figs)} figures present" + (f"; missing {missing}" if missing else ""))
    pf = pq.ParquetFile(out_rev)
    cols = pf.schema_arrow.names
    prod = pd.read_csv(out_prod, dtype={"product_id": str})
    rec("V02", "Processed files can be loaded", "PASS" if pf.metadata.num_rows == n_out and len(prod) == len(ctx["prod"]) else "FAIL",
        f"reviews_clean.parquet {pf.metadata.num_rows:,} rows x {len(cols)} columns; products_clean.csv {len(prod):,} rows")

    # ---- V03 required columns, V04 types ---------------------------------------------------------------------------------
    absent = [c for c in REQUIRED if c not in cols]
    rec("V03", "Required columns present", "PASS" if not absent else "FAIL", f"{len(REQUIRED) - len(absent)}/{len(REQUIRED)} required columns" + (f"; missing {absent}" if absent else ""))
    num = pd.read_parquet(out_rev, columns=["row_id", "rating", "is_recommended", "helpfulness", "total_feedback_count", "total_pos_feedback_count",
                                             "total_neg_feedback_count", "price_usd", "review_date", "has_votes", "recommendation_recorded", "review_year", "review_month",
                                             "rating_group", "product_id", "product_name", "brand_name", "author_id", "reviewer_placeholder_flag",
                                             "repeat_author_product_flag", "crossposted_review_flag", "crosspost_primary_flag", "unique_review_flag",
                                             "text_model_eligible", "review_length", "word_count", "has_text", "very_short_text_flag", "non_latin_text_flag",
                                             "eye_color", "eye_color_std", "hair_color_std", "skin_tone", "skin_tone_std", "helpfulness_defined",
                                             "has_star_phrase", "source_file"])
    d = num.dtypes.astype(str)
    problems = []
    if not pd.api.types.is_integer_dtype(num.rating): problems.append("rating not integer")
    if not str(d["review_date"]).startswith("datetime64"): problems.append("review_date not datetime")
    if str(d["is_recommended"]) not in ("Int8", "int8"): problems.append("is_recommended not nullable Int8")
    for c in ("has_votes", "has_text", "reviewer_placeholder_flag", "repeat_author_product_flag", "unique_review_flag"):
        if num[c].dtype != bool: problems.append(f"{c} not bool")
    if not (num.row_id.is_unique and pd.api.types.is_integer_dtype(num.row_id)): problems.append("row_id not unique integer")
    if not all(pd.api.types.is_string_dtype(num[c]) for c in ("author_id", "product_id")): problems.append("ids not text")
    if not set(num.is_recommended.dropna().unique()) <= {0, 1}: problems.append("is_recommended outside 0/1")
    rec("V04", "Data types are correct", "PASS" if not problems else "FAIL", "; ".join(problems) or "rating int, review_date datetime, flags bool, is_recommended Int8 in {0,1,NA}, ids text, row_id unique")

    # ---- V05 ratings, V06 product ids --------------------------------------------------------------------------------------
    rec("V05", "Ratings within 1-5 and complete", "PASS" if num.rating.between(1, 5).all() else "FAIL", f"min {num.rating.min()}, max {num.rating.max()}, missing {int(num.rating.isna().sum())}")
    ids_in_cat = num.product_id.isin(prod.product_id).all()
    one_name = num.groupby("product_id")[["product_name", "brand_name"]].nunique().max().max()
    one_price = num.groupby("product_id")["price_usd"].nunique().max()
    fmt = num.product_id.str.fullmatch(r"P\d+").all()
    rec("V06", "Product IDs handled consistently", "PASS" if ids_in_cat and one_name == 1 and one_price == 1 and fmt else "FAIL",
        f"{num.product_id.nunique():,} product IDs; all in catalogue: {bool(ids_in_cat)}; max names/brands per ID: {one_name}; max prices per ID: {one_price}; all match 'P<digits>': {bool(fmt)}")

    # ---- V07 / V09 / V10: compare processed original columns with the raw CSVs, file by file ------------------------------------
    raw_cols = RAW_KEY_COLS + [config.COUNTER_COL]
    hashes, mismatches, kept_rows, removed_rows = [], {}, 0, 0
    for rf in ctx["review_files"]:
        start = 0
        # compare in chunks of 100,000 raw rows so that memory stays small (whole files do not fit in 4 GB next to the pipeline state)
        for raw in pd.read_csv(rf, dtype=config.ID_DTYPES, chunksize=100_000, low_memory=False):
            raw["source_row"] = np.arange(start, start + len(raw))
            proc = pd.read_parquet(out_rev, columns=["source_row"] + raw_cols,
                                   filters=[("source_file", "==", rf.name), ("source_row", ">=", start), ("source_row", "<", start + len(raw))])
            start += len(raw)
            kept_rows += len(proc)
            removed_rows += len(raw) - len(proc)
            raw = raw.set_index("source_row").loc[proc.source_row]
            proc = proc.set_index("source_row")
            for c in raw_cols:
                x, y = raw[c], proc[c]
                if c == "is_recommended": x, y = x.astype("float64"), y.astype("float64")
                same = (x == y) | (x.isna() & y.isna())
                if not bool(same.all()): mismatches[c] = mismatches.get(c, 0) + int((~same).sum())
            hashes.append(pd.util.hash_pandas_object(proc[RAW_KEY_COLS], index=False).to_numpy())
            del raw, proc
    allh = pd.Series(np.concatenate(hashes))
    dup_left = int(allh.duplicated().sum())
    rec("V07", "Exact duplicates removed", "PASS" if dup_left == 0 else "FAIL", f"{dup_left} duplicated rows (18 raw columns) in the processed data")
    rec("V10", "Original columns unchanged for every retained row", "PASS" if not mismatches else "FAIL",
        f"{kept_rows:,} retained rows compared with the raw files on 19 original columns; value differences: {mismatches or 0}")
    audit = pd.read_csv(config.TABLES_DIR / "w3_duplicate_audit_removed_rows.csv", dtype={"author_id": str, "product_id": str})
    rec("V08", "Row counts reconcile (input - removed = output)", "PASS" if n_in - len(audit) == n_out == kept_rows and removed_rows == len(audit) and audit.kept_row_id.isin(num.row_id).all() else "FAIL",
        f"{n_in:,} input - {len(audit):,} removed (audit file) = {n_out:,} output; rows absent from output vs raw files: {removed_rows}; every audit row points to a retained row: {bool(audit.kept_row_id.isin(num.row_id).all())}")

    # missing-value measurement
    raw_missing = S["missing"]["columns_with_missing"]
    removed_missing = {c: int(audit[c].isna().sum()) for c in ("is_recommended", "review_text", "helpfulness")}
    exp_rec = ctx["stats"]["missing_before"]["is_recommended"] - removed_missing["is_recommended"]
    got_rec = int(num.is_recommended.isna().sum())
    rec("V09", "Missing values measured and not imputed", "PASS" if got_rec == exp_rec and S["missing_handling"]["imputed_cells"] == 0 and not mismatches else "FAIL",
        f"is_recommended missing {got_rec:,} (raw {ctx['stats']['missing_before']['is_recommended']:,} minus {removed_missing['is_recommended']} in removed duplicates = {exp_rec:,}); cells imputed: {S['missing_handling']['imputed_cells']}")

    # ---- V11 helpfulness, V12 invalid values ------------------------------------------------------------------------------------
    h_ok = bool((num.helpfulness.isna() == (~num.has_votes)).all()) and bool((num.has_votes == (num.total_feedback_count > 0)).all()) and bool((num.helpfulness_defined == num.has_votes).all())
    rec("V11", "Zero votes distinguished from missing helpfulness", "PASS" if h_ok else "FAIL",
        f"helpfulness missing exactly when total_feedback_count = 0: {h_ok}; {int((~num.has_votes).sum()):,} undefined rows")
    inv = {"price<=0": int((num.price_usd <= 0).sum()), "negative votes": int((num[["total_feedback_count", "total_pos_feedback_count", "total_neg_feedback_count"]] < 0).any(axis=1).sum()),
           "pos+neg!=total": int((num.total_feedback_count != num.total_pos_feedback_count + num.total_neg_feedback_count).sum()),
           "helpfulness outside 0-1": int(((num.helpfulness < 0) | (num.helpfulness > 1)).sum()),
           "date outside 2008-2023": int(((num.review_date < "2008-01-01") | (num.review_date > "2023-12-31")).sum())}
    rec("V12", "Invalid values detected", "PASS" if sum(inv.values()) == 0 else "FAIL", f"{inv}")

    # ---- V13 flags -----------------------------------------------------------------------------------------------------------------------
    D = S["duplicates"]
    rep_now = int(num.repeat_author_product_flag.sum())
    ok13 = rep_now == D["repeat_flagged_after_dedup"] == D["repeat_flagged_before_dedup"] - D["exact_duplicate_extra_copies"] and int(num.reviewer_placeholder_flag.sum()) == D["placeholder_rows_before"]
    rec("V13", "Repeat-review and placeholder flags", "PASS" if ok13 else "FAIL",
        f"repeat author-product flag: {D['repeat_flagged_before_dedup']:,} before dedup, {rep_now:,} after (= {D['repeat_flagged_before_dedup']:,} - {D['exact_duplicate_extra_copies']}); placeholder rows flagged {int(num.reviewer_placeholder_flag.sum())}")

    # ---- V14 standardisation ----------------------------------------------------------------------------------------------------------------
    grey_raw = int((num.eye_color == "Grey").sum())
    ok14 = (num.eye_color_std == "Grey").sum() == 0 and grey_raw > 0 and {"brown", "brunette"} <= set(num.hair_color_std.dropna()) and (num.skin_tone_std == "notSureST").sum() == 0 and (num.skin_tone == "notSureST").sum() > 0
    rec("V14", "Standardisation preserves originals", "PASS" if ok14 else "FAIL",
        f"eye_color_std has no 'Grey' (original keeps {grey_raw:,}); hair_color_std keeps both 'brown' and 'brunette'; skin_tone_std has no 'notSureST' (original keeps {int((num.skin_tone == 'notSureST').sum())})")

    # ---- V15 text ------------------------------------------------------------------------------------------------------------------------------------
    t7 = load_step(7)
    bad = dict.fromkeys(["upper", "html", "url", "star", "neg_lost", "empty_unflagged"], 0)
    neg_rows = 0
    pf_t = pq.ParquetFile(out_rev)
    for batch in pf_t.iter_batches(batch_size=100_000, columns=["review_text_norm", "review_text_tokens", "has_text", "non_latin_text_flag", "very_short_text_flag"]):
        b = batch.to_pandas()
        nm, tk = b.review_text_norm, b.review_text_tokens
        bad["upper"] += int(nm.str.contains(r"[A-Z]", regex=True, na=False).sum())
        bad["html"] += int(nm.str.contains(r"<|>", regex=True, na=False).sum())
        bad["url"] += int(nm.str.contains(r"://|www\.", regex=True, na=False).sum())
        bad["star"] += int(nm.str.contains(t7.RE_STAR, regex=True, na=False).sum())
        has_neg = nm.str.contains(NEG_RE, regex=True, na=False)
        neg_rows += int(has_neg.sum())
        bad["neg_lost"] += int((has_neg & ~tk.str.contains(NEG_RE, regex=True, na=False)).sum())
        empty = b.has_text & (nm.fillna("").str.len() == 0)
        bad["empty_unflagged"] += int((empty & ~(b.non_latin_text_flag | b.very_short_text_flag)).sum())
    rec("V15a", "Text normalisation leaves no HTML, URL, upper case or star phrase", "PASS" if bad["upper"] + bad["html"] + bad["url"] + bad["star"] == 0 else "FAIL", f"remaining: {bad}")
    rec("V15b", "Negations preserved in the stop-word-reduced text", "PASS" if bad["neg_lost"] == 0 and neg_rows > 0 else "FAIL",
        f"{neg_rows:,} reviews contain a negation word; reviews that lost all negations after stop-word removal: {bad['neg_lost']}")
    prot_in_stop = sorted(w for w in t7.PROTECTED if w in ctx["stopwords"])
    out_unit = ctx["stats"]["text"]["unit_test_outputs"]
    unit_ok = "not" in out_unit[0].split() and "no" in out_unit[1].split() and "never" in out_unit[1].split() and "thick" in out_unit[2].split() and "irritation" in out_unit[1].split() and "urltoken" in out_unit[3].split() and "2" not in out_unit[3].split()
    rec("V15c", "Protected terms never in the stop-word list; unit tests", "PASS" if not prot_in_stop and unit_ok else "FAIL",
        f"protected words found in stop list: {prot_in_stop or 'none'}; unit-test outputs: {out_unit}")
    rec("V15d", "Empty normalised texts are explained", "PASS" if bad["empty_unflagged"] == 0 else "FAIL", f"rows with text but empty normalised text and no non-Latin/very-short flag: {bad['empty_unflagged']}")
    rec("V15e", "Language detection", "NOT TESTED", "No language-identification library was used; Latin-script non-English reviews (e.g. Spanish) are not separated, only non-Latin scripts are flagged")

    # ---- V16 features -----------------------------------------------------------------------------------------------------------------------------------
    rg = pd.cut(num.rating, [0, 2, 3, 5], labels=["negative", "neutral", "positive"]).astype(str)
    f_ok = bool((num.review_length.dropna() >= 0).all() and (num.word_count.dropna() >= 0).all() and num.review_month.between(1, 12).all()
                and num.review_year.between(2008, 2023).all() and (rg == num.rating_group.astype(str)).all()
                and int(num.unique_review_flag.sum()) == n_out - int((num.crossposted_review_flag & ~num.crosspost_primary_flag).sum()))
    und = S["features"]["undocumented_columns"]
    rec("V16", "Feature values are consistent and every added column is documented", "PASS" if f_ok and not und else "FAIL",
        f"value checks ok: {f_ok}; derived columns {S['features']['derived_columns']}, documented {S['features']['documented_features']}, undocumented {und or 'none'}")

    # ---- V17 raw files unchanged ---------------------------------------------------------------------------------------------------------------------------
    mp = config.RESULTS_DIR / "raw_manifest.json"
    if mp.exists():
        man = {m["file"]: m for m in json.load(open(mp))}
        files = ctx["review_files"] + [ctx["product_file"]]
        diff = [p.name for p in files if p.name not in man or sha256_file(p) != man[p.name]["sha256"] or p.stat().st_size != man[p.name]["bytes"]]
        wk2 = all(m.get("matches_week2") for m in man.values())
        rec("V17", "Raw files unchanged since step 01 (SHA-256) and equal to Week 2", "PASS" if not diff and wk2 else "FAIL", f"{len(files) - len(diff)}/{len(files)} files identical to the step-01 manifest; manifest matches Week 2 checksums: {wk2}")
    else:
        rec("V17", "Raw files unchanged", "NOT TESTED", "results/raw_manifest.json is missing; run step 01 first")

    # ---- V18 modelling readiness (no model is trained) -----------------------------------------------------------------------------------------------
    el = num[num.text_model_eligible & num.unique_review_flag].copy()
    grp = np.where(el.reviewer_placeholder_flag, "ph_" + el.row_id.astype(str), el.author_id)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.SEED).split(el, groups=grp))
    overlap = len(set(grp[tr]) & set(grp[te]))
    sh_tr = el.rating_group.iloc[tr].value_counts(normalize=True)
    sh_te = el.rating_group.iloc[te].value_counts(normalize=True)
    gap = float((sh_tr - sh_te).abs().max() * 100)
    cp_split = el[el.crossposted_review_flag].index
    rec("V18a", "Author-grouped train/test split has no reviewer overlap", "PASS" if overlap == 0 else "FAIL",
        f"{len(el):,} eligible reviews, {len(tr):,} train / {len(te):,} test, reviewer groups shared: {overlap}; largest rating-group share gap {gap:.2f} percentage points (seed {config.SEED})")
    neg_share = float(100 * (num.rating_group == "negative").mean())
    rec("V18b", "Class balance for sentiment/rating modelling", "WARNING" if neg_share < 15 else "PASS",
        f"negative (1-2 star) share {neg_share:.1f}%, neutral {100 * (num.rating_group == 'neutral').mean():.1f}%, positive {100 * (num.rating_group == 'positive').mean():.1f}%: use stratified splits, class weights and macro-F1/PR-AUC")
    rec("V18c", "Recommendation label availability for H1", "WARNING", f"is_recommended exists for {100 * num.recommendation_recorded.mean():.1f}% of reviews, almost all from 2018 onward; H1 must be tested on recorded reviews only and era-checked")
    P1, P2 = S["missing"]["profile_missing_pct_2008_2016"], S["missing"]["profile_missing_pct_2018plus"]
    rec("V18f", "Profile attributes for H3 segment analysis", "WARNING", f"eye/hair/skin-tone/skin-type are blank in {P1['eye_color']:.0f}%/{P1['hair_color']:.0f}%/{P1['skin_tone']:.0f}%/{P1['skin_type']:.0f}% of 2008-2016 reviews but {P2['eye_color']:.1f}%/{P2['hair_color']:.1f}%/{P2['skin_tone']:.1f}%/{P2['skin_type']:.1f}% from 2018: segment analyses must use 2018+ (or control for era)")
    yrs = num.groupby("review_year").size()
    rec("V18d", "Time-based split feasible", "PASS" if yrs.loc[2021:2023].min() >= 1000 else "WARNING", f"reviews per year 2021/2022/2023: {int(yrs.loc[2021]):,}/{int(yrs.loc[2022]):,}/{int(yrs.loc[2023]):,} (2023 covers January-March only)")
    rec("V18e", "Label leakage from review text", "PASS" if bad["star"] == 0 else "FAIL", f"{int(num.has_star_phrase.sum()):,} raw reviews quote a star rating; star phrases remaining in normalised text: {bad['star']}")

    # ---- V19 reproducibility ---------------------------------------------------------------------------------------------------------------------------------
    import hashlib
    fp_path = config.RESULTS_DIR / "output_fingerprint_history.json"
    fp = S["features"]["output_fingerprint_non_text_columns"]
    code_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(config.WEEK3.glob("code/*.py")))).hexdigest()[:16]
    hist = json.load(open(fp_path)) if fp_path.exists() else []
    same_code = [h for h in hist if h.get("code_hash") == code_hash]
    # The fingerprint is only comparable between runs of IDENTICAL code, otherwise a legitimate code change would look like randomness.
    if same_code:
        rec("V19", "Deterministic re-run (same input + same code -> same output)", "PASS" if same_code[-1]["fingerprint"] == fp else "FAIL",
            f"fingerprint of all non-text output columns {'identical to' if same_code[-1]['fingerprint'] == fp else 'DIFFERENT from'} the previous run of the same code (code hash {code_hash}; {len(same_code) + 1} runs of this code)")
    else:
        rec("V19", "Deterministic re-run (same input + same code -> same output)", "NOT TESTED", f"first execution of this code version ({code_hash}); the fingerprint is stored and compared at the next run")
    hist.append({"fingerprint": fp, "rows": n_out, "code_hash": code_hash})
    write_json(hist, fp_path)
    rec("V20", "Portability to other Python versions / operating systems", "NOT TESTED", "executed only with Python 3.12 on Linux; see README for the tested library versions")
    rec("V21", "Outliers", "WARNING", f"{S['outliers']['rows_flagged_any_outlier']:,} rows carry an outlier flag; all were retained after investigation (no invalid values), analysts can filter with the flags")
    rec("V22", "Free-product disclosure flag accuracy", "WARNING", "keyword rule; in a random spot check of 30 flagged reviews (seed 7) all 30 stated that a brand-provided free/complimentary/sample product was received, but the check was read by the pipeline author, it measures precision only (recall unknown) and is not an independent labelled test")

    # ---- report ---------------------------------------------------------------------------------------------------------------------------------------------------------
    rep = pd.DataFrame(res)
    counts = rep.status.value_counts().to_dict()
    rep.to_csv(config.TABLES_DIR / "w3_t14_validation_report.csv", index=False)
    write_json({"counts": counts, "checks": res}, config.RESULTS_DIR / "09_validation.json")
    lines = ["# Week 3 validation report", "", f"Run on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}; {len(rep)} checks: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), "",
             "| ID | Check | Status | Detail |", "|---|---|---|---|"] + [f"| {r['id']} | {r['check']} | **{r['status']}** | {str(r['detail']).replace('|', '/')} |" for r in res]
    (config.DOCS_DIR / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    ctx["validation_counts"] = counts
    ctx["log"].info("VALIDATION SUMMARY: %s", counts)
    try:
        load_step(11).render_scorecard(ctx)
    except Exception as e:      # the scorecard is a figure only; never hide validation results behind it
        ctx["log"].warning("scorecard not drawn: %s", e)
    if counts.get("FAIL", 0):
        raise SystemExit(f"{counts['FAIL']} validation check(s) FAILED - see week3/docs/validation_report.md")


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(9)
