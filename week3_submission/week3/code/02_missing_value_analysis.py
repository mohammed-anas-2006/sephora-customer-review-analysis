"""STEP 02 - Missing-value analysis (diagnosis only; nothing is changed).

Question answered for every column: is the value missing because it is
  (a) structurally absent (the platform did not collect it in that period),
  (b) undefined (it cannot exist, e.g. a helpfulness share with zero votes),
  (c) optional (the reviewer chose not to provide it; for the profile attributes only from 2017/2018), or
  (d) unrelated to the review (random)?
The answer decides the treatment in step 03, so it is tested with data, not assumed.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

import config
from common import write_json

RAW_COLS = ["author_id", "rating", "is_recommended", "helpfulness", "total_feedback_count",
            "total_neg_feedback_count", "total_pos_feedback_count", "submission_time", "review_text",
            "review_title", "skin_tone", "eye_color", "skin_type", "hair_color", "product_id",
            "product_name", "brand_name", "price_usd"]

MEANING = {   # hypothesis per column, tested below
    "is_recommended": "structural: field not collected before 2017",
    "helpfulness": "undefined: share of voters, impossible when there are 0 votes",
    "review_text": "absent text (rating-only review)",
    "review_title": "optional field",
    "skin_type": "self-reported profile: sparsely collected before 2017, optional afterwards",
    "skin_tone": "self-reported profile: sparsely collected before 2017, optional afterwards",
    "eye_color": "self-reported profile: not collected before 2017, optional afterwards",
    "hair_color": "self-reported profile: not collected before 2017, optional afterwards",
}


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))) if min(ct.shape) > 1 else 0.0


def run(ctx):
    df, N = ctx["df"], len(ctx["df"])
    year = pd.to_datetime(df.submission_time, format="%Y-%m-%d", errors="coerce").dt.year
    S = {}

    # 1. per-column summary
    miss = df[RAW_COLS].isna().sum()
    tab = pd.DataFrame({"column": miss.index, "missing": miss.values.astype(int)})
    tab["pct_of_rows"] = (100 * tab.missing / N).round(2)
    tab["interpretation"] = tab.column.map(MEANING).fillna("complete")
    tab = tab.sort_values("missing", ascending=False)
    tab.to_csv(config.TABLES_DIR / "w3_t04_missing_summary.csv", index=False)
    ctx["stats"]["missing_before"] = miss.astype(int).to_dict()
    S["total_missing_cells_raw"] = int(miss.sum())
    S["columns_with_missing"] = int((miss > 0).sum())

    # 2. is_recommended: structural or random?  Missing share by year, and (inside 2017, the
    #    transition year) is the chance of being blank related to the star rating?
    by_year = pd.DataFrame({"reviews": year.value_counts().sort_index(),
                            "rec_missing": df.is_recommended.isna().groupby(year).sum()})
    by_year["rec_missing_pct"] = (100 * by_year.rec_missing / by_year.reviews).round(2)
    for c in ("review_text", "skin_type", "skin_tone", "eye_color", "hair_color", "review_title"):
        by_year[f"{c}_missing_pct"] = (100 * df[c].isna().groupby(year).mean()).round(2)
    by_year.to_csv(config.TABLES_DIR / "w3_t05_missing_by_year.csv")
    m17 = year == 2017
    S["rec_2017_missing_vs_rating_cramers_v"] = round(cramers_v(df.loc[m17, "is_recommended"].isna(), df.loc[m17, "rating"]), 4)
    S["rec_2017_mean_rating_missing"] = round(float(df.loc[m17 & df.is_recommended.isna(), "rating"].mean()), 3)
    S["rec_2017_mean_rating_present"] = round(float(df.loc[m17 & df.is_recommended.notna(), "rating"].mean()), 3)
    S["rec_missing_before_2017_pct"] = round(float(100 * df.loc[year < 2017, "is_recommended"].isna().mean()), 2)
    S["rec_missing_2018plus_pct"] = round(float(100 * df.loc[year >= 2018, "is_recommended"].isna().mean()), 3)

    # 3. helpfulness vs zero votes
    nv = df.total_feedback_count == 0
    S["helpfulness_missing_iff_zero_votes"] = bool(((df.helpfulness.isna()) == nv).all())
    S["zero_vote_reviews"] = int(nv.sum())

    # 4. missing review text: is it related to rating? (matters for excluding it from text tasks)
    tm = df.review_text.isna()
    S["text_missing_pct_by_rating"] = (100 * tm.groupby(df.rating).mean()).round(3).to_dict()
    S["text_missing_vs_rating_cramers_v"] = round(cramers_v(tm, df.rating), 4)

    # 5. profile attributes: missing together (profile left blank) or independently?
    prof = df[config.LABEL_COLS].isna()
    k = prof.sum(axis=1)
    S["profile_missing_pct_2008_2016"] = {c: round(float(100 * df.loc[year < 2017, c].isna().mean()), 2) for c in config.LABEL_COLS}
    S["profile_missing_pct_2018plus"] = {c: round(float(100 * df.loc[year >= 2018, c].isna().mean()), 2) for c in config.LABEL_COLS}
    S["profile_missing_count_distribution"] = k.value_counts().sort_index().to_dict()
    S["profile_all_four_missing"] = int((k == 4).sum())
    S["profile_none_missing"] = int((k == 0).sum())
    pairs = {f"{a}|{b}": round(float((prof[a] & prof[b]).sum() / max(1, (prof[a] | prof[b]).sum())), 3)
             for i, a in enumerate(config.LABEL_COLS) for b in config.LABEL_COLS[i + 1:]}
    S["profile_missing_jaccard"] = pairs
    S["attr_missing_vs_rating_cramers_v"] = {c: round(cramers_v(df[c].isna(), df.rating), 4) for c in config.LABEL_COLS}

    ctx["stats"]["missing"] = S
    write_json(S, config.RESULTS_DIR / "02_missing_value_analysis.json")
    ctx["log"].info("missing cells (18 raw columns): %s; is_recommended blank 2008-2016: %s%%; 2018+: %s%%",
                    f"{S['total_missing_cells_raw']:,}", S["rec_missing_before_2017_pct"], S["rec_missing_2018plus_pct"])


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(2)
