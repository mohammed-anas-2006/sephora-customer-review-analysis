"""STEP 05 - Outlier investigation (IQR) and treatment decision.

Method: Tukey fences (Tukey, 1977). Q1 - k*IQR and Q3 + k*IQR with k = 1.5 (mild) and k = 3 (extreme).
The variables here are strongly right-skewed (long reviews, viral votes, luxury prices), so the fences
are computed on log(1 + x) as well as on the raw scale; the log-scale fence is used for flagging because
the raw-scale fence of a skewed variable flags a large share of perfectly ordinary values.

TREATMENT RULE (decided before looking at results)
  REMOVE  only a record that is impossible or carries no information (invalid value). 
  FLAG    an extreme but plausible value; the original value stays untouched.
  CAP     only in a separate *_capped column for methods sensitive to extremes (never overwriting).
  RETAIN  everything else. Rating is ordinal (1-5) and bounded, so it is not tested for outliers.
Each flagged group is checked against the data (what are these records?) before the decision is final.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from common import log_op, write_json


def fences(s: pd.Series, log: bool = False) -> dict:
    x = np.log1p(s.dropna().astype(float)) if log else s.dropna().astype(float)
    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    f = {"q1": q1, "q3": q3, "iqr": iqr, "mild_hi": q3 + 1.5 * iqr, "ext_hi": q3 + 3 * iqr}
    if log:
        f = {k: (float(np.expm1(v)) if k not in ("iqr",) else float(v)) for k, v in f.items()}
    return {k: float(v) for k, v in f.items()}


def describe_variable(name, s, level):
    s = s.dropna().astype(float)
    raw, lg = fences(s), fences(s, log=True)
    return {"variable": name, "level": level, "n": len(s), "min": s.min(), "median": s.median(), "mean": round(s.mean(), 2), "max": s.max(),
            "q1": raw["q1"], "q3": raw["q3"], "raw_mild_fence": round(raw["mild_hi"], 1), "raw_extreme_fence": round(raw["ext_hi"], 1),
            "n_above_raw_mild": int((s > raw["mild_hi"]).sum()), "n_above_raw_extreme": int((s > raw["ext_hi"]).sum()),
            "log_scale_extreme_fence": round(lg["ext_hi"], 1), "n_above_log_extreme": int((s > lg["ext_hi"]).sum()),
            "pct_above_log_extreme": round(100 * (s > lg["ext_hi"]).mean(), 3)}


def run(ctx):
    df = ctx["df"]
    n = len(df)
    S = {}
    ex = []   # example/investigation rows

    # base measures (also registered as features in step 08)
    df["review_length"] = df.review_text.str.len().astype("Int32")
    df["word_count"] = df.review_text.str.count(r"\S+").astype("Int32")

    # ---- product-level and author-level tables ----------------------------------------------------
    prod = df.groupby("product_id").agg(price=("price_usd", "first"), n_reviews=("row_id", "size"),
                                         name=("product_name", "first"), brand=("brand_name", "first")).reset_index()
    per_author = df.loc[~df.reviewer_placeholder_flag].groupby("author_id").size()
    votes = df.loc[df.has_votes, "total_feedback_count"]

    rows = [describe_variable("review_length (characters)", df.review_length, "review"),
            describe_variable("word_count", df.word_count, "review"),
            describe_variable("total_feedback_count (reviews with >=1 vote)", votes, "review"),
            describe_variable("total_pos_feedback_count (reviews with >=1 vote)", df.loc[df.has_votes, "total_pos_feedback_count"], "review"),
            describe_variable("total_neg_feedback_count (reviews with >=1 vote)", df.loc[df.has_votes, "total_neg_feedback_count"], "review"),
            describe_variable("price_usd (one value per product)", prod.price, "product"),
            describe_variable("reviews per product", prod.n_reviews, "product"),
            describe_variable("reviews per author (excl. placeholders)", per_author, "author")]
    summ = pd.DataFrame(rows)
    summ.to_csv(config.TABLES_DIR / "w3_t09_outlier_summary.csv", index=False)
    S["summary"] = summ.set_index("variable")[["n", "max", "median", "n_above_raw_extreme", "n_above_log_extreme", "pct_above_log_extreme"]].to_dict("index")

    # ---- review length: what are the extremes? ------------------------------------------------------
    wc_f = fences(df.word_count, log=True)
    hi = df.word_count > wc_f["ext_hi"]
    df["word_count_outlier_flag"] = hi.fillna(False).astype(bool)
    df["very_short_text_flag"] = (df.word_count <= 2).fillna(False).astype(bool)
    has_letter = df.review_text.str.contains(r"[A-Za-z]", regex=True)
    # investigation showed these are reviews written entirely in non-Latin scripts (Chinese, Russian), not garbage
    df["non_latin_text_flag"] = (df.has_text & ~has_letter.fillna(False)).astype(bool)
    longest = df.loc[df.has_text].nlargest(8, "word_count")
    for r in longest.itertuples():
        words = r.review_text.lower().split()
        ex.append({"variable": "word_count (longest)", "item": f"row_id {r.row_id}", "value": int(r.word_count),
                   "detail": f"unique-word ratio {len(set(words)) / len(words):.2f}; rating {r.rating}; {r.review_text[:110]!r}"})
    longest_ratio = np.mean([len(set(t.lower().split())) / len(t.split()) for t in longest.review_text])
    S["longest_reviews_mean_unique_word_ratio"] = round(float(longest_ratio), 3)
    S["word_count_log_extreme_fence"] = round(wc_f["ext_hi"], 1)
    S["word_count_outliers_flagged"] = int(df.word_count_outlier_flag.sum())
    S["very_short_text_rows"] = int(df.very_short_text_flag.sum())
    S["one_word_text_rows"] = int((df.word_count <= 1).sum())
    S["non_latin_text_rows"] = int(df.non_latin_text_flag.sum())
    short_top = df.loc[df.very_short_text_flag, "review_text"].str.lower().str.strip().value_counts().head(8)
    for t, c in short_top.items():
        ex.append({"variable": "very short text (<=2 words)", "item": repr(t), "value": int(c), "detail": "most frequent very short review texts"})
    for r in df.loc[df.non_latin_text_flag].head(5).itertuples():
        ex.append({"variable": "text with no Latin letters", "item": f"row_id {r.row_id}", "value": int(r.word_count), "detail": repr(r.review_text[:60])})

    # ---- votes ---------------------------------------------------------------------------------------
    vf = fences(votes, log=True)
    df["votes_outlier_flag"] = (df.total_feedback_count > vf["ext_hi"]) & df.has_votes
    for r in df.nlargest(6, "total_feedback_count").itertuples():
        ex.append({"variable": "total_feedback_count (highest)", "item": f"row_id {r.row_id}", "value": int(r.total_feedback_count),
                   "detail": f"pos {r.total_pos_feedback_count}, neg {r.total_neg_feedback_count}, helpfulness {r.helpfulness:.2f}, rating {r.rating}, {r.product_name[:50]}"})
    S["votes_log_extreme_fence"] = round(vf["ext_hi"], 1)
    S["votes_outliers_flagged"] = int(df.votes_outlier_flag.sum())
    S["votes_max"] = int(df.total_feedback_count.max())
    S["votes_pos_plus_neg_equals_total_all_rows"] = bool((df.total_feedback_count == df.total_pos_feedback_count + df.total_neg_feedback_count).all())

    # ---- price -----------------------------------------------------------------------------------------
    pf = fences(prod.price, log=True)
    pf_raw = fences(prod.price)
    hi_prod = set(prod.loc[prod.price > pf["ext_hi"], "product_id"])
    df["price_outlier_flag"] = df.product_id.isin(hi_prod)
    for r in prod.nlargest(8, "price").itertuples():
        ex.append({"variable": "price_usd (highest products)", "item": r.name[:60], "value": float(r.price), "detail": f"{r.brand}; {r.n_reviews} reviews"})
    cat_price = ctx["prod"].set_index("product_id").price_usd
    S["review_price_equals_catalogue_price_all_products"] = bool((prod.set_index("product_id").price == cat_price.reindex(prod.product_id).to_numpy()).all())
    S["price_log_extreme_fence"] = round(pf["ext_hi"], 1)
    S["price_raw_extreme_fence"] = round(pf_raw["ext_hi"], 1)
    S["price_outlier_products"] = len(hi_prod)
    S["price_outlier_reviews"] = int(df.price_outlier_flag.sum())
    S["price_min"], S["price_max"] = float(prod.price.min()), float(prod.price.max())
    df["price_band"] = pd.cut(df.price_usd, [0, 25, 50, 100, np.inf], labels=["<=25", "25-50", "50-100", ">100"], right=True)

    # ---- does retaining outliers matter? sensitivity -------------------------------------------------------
    inl = ~(df.word_count_outlier_flag | df.votes_outlier_flag | df.price_outlier_flag)
    S["mean_rating_all"] = round(float(df.rating.mean()), 4)
    S["mean_rating_without_flagged"] = round(float(df.loc[inl, "rating"].mean()), 4)
    S["mean_rating_word_count_outliers"] = round(float(df.loc[df.word_count_outlier_flag, "rating"].mean()), 3)
    S["mean_rating_votes_outliers"] = round(float(df.loc[df.votes_outlier_flag, "rating"].mean()), 3)
    S["mean_rating_price_outliers"] = round(float(df.loc[df.price_outlier_flag, "rating"].mean()), 3)
    m = df.word_count.notna()
    S["spearman_wordcount_rating_all"] = round(float(spearmanr(df.loc[m, "word_count"].astype(float), df.loc[m, "rating"]).statistic), 4)
    m2 = m & ~df.word_count_outlier_flag
    S["spearman_wordcount_rating_without_outliers"] = round(float(spearmanr(df.loc[m2, "word_count"].astype(float), df.loc[m2, "rating"]).statistic), 4)
    S["rows_flagged_any_outlier"] = int((~inl).sum())

    # ---- capped copies for outlier-sensitive methods (original columns untouched) -----------------------------
    cap = fences(df.word_count)["ext_hi"]
    df["word_count_capped"] = df.word_count.clip(upper=int(cap)).astype("Int32")
    df["votes_log1p"] = np.log1p(df.total_feedback_count.astype(float))
    S["word_count_cap_value"] = int(cap)
    S["word_count_values_capped"] = int((df.word_count > cap).sum())

    # ---- decision: nothing invalid -> nothing removed ---------------------------------------------------------
    invalid = int(((df.price_usd <= 0) | df.price_usd.isna() | ~df.rating.isin([1, 2, 3, 4, 5])).sum())
    S["invalid_records_removed"] = invalid
    log_op(ctx, "05", "Flag review-length outliers (log-scale IQR extreme fence)", S["word_count_outliers_flagged"], n, n, "Retained; original text untouched")
    log_op(ctx, "05", "Flag very short (<=2 words) and non-Latin-script texts", S["very_short_text_rows"] + S["non_latin_text_rows"], n, n, "Retained; excluded from English text modelling only")
    log_op(ctx, "05", "Flag helpfulness-vote outliers", S["votes_outliers_flagged"], n, n, "Retained; votes_log1p provided")
    log_op(ctx, "05", "Flag reviews of extreme-price products", S["price_outlier_reviews"], n, n, "Retained; prices verified against catalogue")
    log_op(ctx, "05", "Remove invalid records (impossible rating/price)", invalid, n, n, "None found; no outlier removed")
    pd.DataFrame(ex).to_csv(config.TABLES_DIR / "w3_t10_outlier_examples.csv", index=False)
    ctx["stats"]["outliers"] = S
    write_json(S, config.RESULTS_DIR / "05_outlier_detection.json")


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(5)
