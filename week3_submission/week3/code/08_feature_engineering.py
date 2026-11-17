"""STEP 08 - Feature engineering, documentation of every derived column, and writing of the processed data.

Only features that follow from the available columns and serve a stated analysis are created. Every column that
the pipeline adds is documented in FEATURES (purpose, source columns, calculation, relevance, limitation, leakage
note); step 09 fails if an added column is missing from this catalogue, so documentation cannot drift from the data.
Nothing here uses the target of a future model in a way that would leak it: see the leakage_note column.
"""
import numpy as np
import pandas as pd

import config
from common import PROVENANCE_COLS, log_op, write_json

RAW_ORIGINAL = ["Unnamed: 0", "author_id", "rating", "is_recommended", "helpfulness", "total_feedback_count", "total_neg_feedback_count",
                "total_pos_feedback_count", "submission_time", "review_text", "review_title", "skin_tone", "eye_color", "skin_type",
                "hair_color", "product_id", "product_name", "brand_name", "price_usd"]
MIN_N = 508     # Week 2 sample-size rule: products with >= 508 reviews give a +/-0.10 margin on mean rating (see Week 2 report)

LEAK_R = "Derived from rating: never use as a predictor of rating or sentiment."
FEATURES = [  # name, step, purpose, source columns, calculation, analytical relevance, limitation, leakage note
 ("row_id", "01/loader", "Unique, stable row key", "source file order", "0..N-1 over the sorted raw files", "Traceability of every processed row", "Order depends on sorted file names", "none"),
 ("source_file", "01/loader", "Provenance", "raw file name", "Name of the CSV the row came from", "Audit trail to the raw data", "none", "none"),
 ("source_row", "01/loader", "Provenance", "raw line", "0-based row position inside source_file", "Audit trail to the raw data", "none", "none"),
 ("review_date", "03", "Typed date for time analysis", "submission_time", "pd.to_datetime(format %Y-%m-%d), strict", "Trends, eras, time-based splits", "Day precision only; no time of day", "none"),
 ("recommendation_recorded", "03", "Marks reviews where a recommendation choice exists", "is_recommended", "is_recommended is not missing", "Prevents treating blanks as 'not recommended' (H1)", "True is almost entirely 2018 onward", "Perfectly determined by date era, not by opinion"),
 ("recommendation_era", "03", "Names the missingness mechanism", "review_date", "2008-2016 / 2017 / 2018+", "Lets H1 be tested only where data exist", "Boundaries come from observed blank rates", "none"),
 ("has_votes", "03", "Separates zero votes from unknown", "total_feedback_count", "total_feedback_count > 0", "Helpfulness is defined only when True", "Votes accumulate with review age", "Post-publication information; do not use to predict rating"),
 ("helpfulness_defined", "03", "Same information as has_votes, for the helpfulness column", "helpfulness", "helpfulness is not missing", "Cross-check of the undefined-value rule", "Identical to has_votes (verified)", "As has_votes"),
 ("has_text", "03", "Review has written text", "review_text", "review_text is not missing", "Selects reviews for text analysis (H2)", "1,444 reviews of the raw data lack text; rating-only reviews are not random across ratings (weak)", "none"),
 ("has_title", "03", "Review has a title", "review_title", "review_title is not missing", "Optional text field availability", "~28% blank", "none"),
 ("n_profile_attributes", "03", "How complete the reviewer's self-reported profile is (0-4)", "skin_type, skin_tone, eye_color, hair_color", "Count of non-missing among the four", "Segment analyses need the profile; shows how many reviews can be segmented", "Self-reported, unverified; mostly 0 before 2017 because the attributes were not collected then (read with review_year)", "none"),
 ("reviewer_placeholder_flag", "04", "Marks non-numeric reviewer IDs (orderGen..., dummyUser)", "author_id", "author_id is not purely digits", "Excludes non-person IDs from reviewer-level analysis and splits", "Only identifies placeholders that follow these two patterns", "none"),
 ("duplicate_group_size", "04", "Size of the exact-duplicate group before removal", "all 18 raw columns", "Rows identical in every raw column except the row counter", "Shows which retained rows had copies", "Pre-removal information", "none"),
 ("duplicate_review_flag", "04", "Retained copy of an exact-duplicate group", "all 18 raw columns", "True for the first copy of each of the 149 groups", "Audit link to w3_duplicate_audit_removed_rows.csv", "Only the retained copy is flagged", "none"),
 ("author_product_occurrence", "04", "Which review (1st, 2nd, ...) of this product by this author", "author_id, product_id, review_date, row_id", "cumcount within (author, product), date order + 1", "Identifies repeat reviews", "Order within one day is by row_id", "none"),
 ("repeat_author_product_flag", "04", "Review is a later review of the same product by the same author", "author_occurrence", "author_product_occurrence > 1", "Independence checks; 5,525 flagged before removal, 5,301 after", "May be legitimate (re-purchase, reformulation)", "none"),
 ("crossposted_review_flag", "04", "Same author posted identical 8+ word text under 2+ product IDs", "author_id, product_id, review_text", "Grouping on lower-cased, space-collapsed text", "Counts each review once; protects product-level comparison (H3)", "Text threshold of 8 words misses short cross-posts", "none"),
 ("crosspost_group_size", "04", "Number of product IDs that carry the same cross-posted review", "as above", "Group size; 1 if not cross-posted", "Weighting / de-duplication of cross-posts", "as above", "none"),
 ("crosspost_primary_flag", "04", "First copy of each cross-posted group", "as above", "Lowest row_id in the group", "Select with unique_review_flag to count each review once", "'First' is by row order, not by importance", "none"),
 ("shared_text_multi_author_flag", "04", "Identical 8+ word text written under different author IDs", "author_id, review_text", "Text group with 2+ authors", "Possible copy-paste or templated reviews", "Not proof of copying", "none"),
 ("templated_text_flag", "04", "Any repeated 8+ word text (cross-post or shared)", "review_text", "Text appears in 2+ non-duplicate rows", "Broad repeated-text indicator", "Broader than the two specific flags", "none"),
 ("review_length", "05", "Length of the review in characters", "review_text", "len(review_text); missing if no text", "Review effort/detail; outlier checks", "Counts spaces and punctuation; missing for rating-only reviews", "none"),
 ("word_count", "05", "Number of whitespace-separated words", "review_text", "count of \\S+", "Review effort; short/long text rules", "Not meaningful for non-space scripts", "none"),
 ("word_count_outlier_flag", "05", "Extreme length (log-scale IQR extreme fence)", "word_count", "word_count > expm1(Q3log + 3 IQRlog)", "Finds unusually long reviews for inspection", "Only 3 flagged; long reviews were verified as genuine", "none"),
 ("very_short_text_flag", "05", "Text of 2 words or fewer", "word_count", "word_count <= 2", "Excluded from text modelling; rating-only-like content", "Includes valid one-word reviews", "none"),
 ("non_latin_text_flag", "05", "Text contains no Latin letters (Chinese, Russian, ...)", "review_text", "no [A-Za-z] in a non-missing text", "English text methods cannot use these rows", "Does not detect Latin-script non-English text (e.g. Spanish)", "none"),
 ("votes_outlier_flag", "05", "Extreme number of helpfulness votes", "total_feedback_count", "log-scale IQR extreme fence among reviews with votes", "Viral reviews dominate vote-weighted statistics", "Valid, kept", "Post-publication information"),
 ("price_outlier_flag", "05", "Review of an extreme-price product", "price_usd", "product price above log-scale IQR extreme fence", "Keeps luxury outliers visible in price analyses", "Prices are one catalogue snapshot", "none"),
 ("word_count_capped", "05", "word_count capped for extreme-sensitive methods", "word_count", "min(word_count, Q3 + 3 IQR)", "Linear models and means less affected by extremes", "Changes values of 14,017 rows in this column only", "none"),
 ("votes_log1p", "05", "Log of vote count", "total_feedback_count", "log(1 + total_feedback_count)", "Skewed vote data become usable in regression", "Zero votes map to 0", "Post-publication information"),
 ("price_band", "05", "Price group used in Week 1 (<=25, 25-50, 50-100, >100 USD)", "price_usd", "pd.cut with right-closed bins", "Comparability with Week 1 price analysis", "Bins are conventional, not data-driven", "none"),
 ("eye_color_std", "06", "Standardised eye colour", "eye_color", "trim spaces; 'Grey' -> 'gray'", "One category per colour for segment analysis", "Original eye_color kept", "none"),
 ("hair_color_std", "06", "Standardised hair colour", "hair_color", "trim spaces only; brown and brunette kept apart", "Segment analysis without unjustified merges", "Original hair_color kept", "none"),
 ("skin_tone_std", "06", "Standardised skin tone", "skin_tone", "trim spaces; 'notSureST' -> missing", "Removes a non-answer from the tone scale", "Original skin_tone kept", "none"),
 ("skin_type_std", "06", "Standardised skin type", "skin_type", "trim spaces only", "Consistent grouping key", "Original skin_type kept", "none"),
 ("skin_tone_unsure_flag", "06", "Reviewer answered 'not sure' for skin tone", "skin_tone", "skin_tone == 'notSureST'", "Keeps the non-answer visible", "70 rows only", "none"),
 ("product_name_std", "06", "Product name with repeated spaces collapsed", "product_name", "regex \\s+ -> single space, strip", "Clean display and text matching; product_id stays the key", "17 names still map to 2+ product IDs", "none"),
 ("has_star_phrase", "07", "Review text states a star rating", "review_text", "regex such as '2 stars', '4/5', 'five stars'", "Shows where rating leaks into text (removed in the normalised text)", "Phrase list is not exhaustive", "LEAKAGE: restates the label; do not use as a predictor."),
 ("has_url", "07", "Review text contains a web link", "review_text", "regex https?:// or www.", "Link-only reviews carry no opinion", "Rare (44 rows)", "none"),
 ("free_product_disclosure_flag", "07", "Reviewer says the product (or a sample) was received free, complimentary or for review", "review_text", "keyword patterns (Influenster, complimentary, in exchange for, free sample, ...); gifts from friends are not matched", "Incentivised reviews can be more positive; allows a sensitivity analysis", "Keyword based; spot check only, not verified labels", "none"),
 ("review_text_norm", "07", "Normalised review text (all words kept)", "review_text", "HTML/URL/accents/quotes/contractions/star phrases/case/punctuation/spaces", "Input for VADER, transformers, phrase search", "Non-Latin text becomes empty; no spelling correction", "Star phrases removed on purpose"),
 ("review_title_norm", "07", "Normalised title", "review_title", "same normalisation", "Optional second text field", "as above", "none"),
 ("review_text_tokens", "07", "Normalised text without stop words", "review_text_norm", "custom stop-word list that protects negations, contrast words and skincare terms", "Input for TF-IDF / topic models (H2)", "Removing stop words discards word order", "none"),
 ("n_tokens_norm", "07", "Word count of normalised text", "review_text_norm", "count of \\S+", "Length after cleaning", "Differs from word_count by removed symbols", "none"),
 ("n_tokens_clean", "07", "Word count after stop-word removal", "review_text_tokens", "count of \\S+", "Content-word density", "as above", "none"),
 ("review_year", "08", "Calendar year of the review", "review_date", "review_date.dt.year", "Time trends, era handling", "none", "none"),
 ("review_month", "08", "Calendar month", "review_date", "review_date.dt.month", "Seasonality (e.g. sun-care complaints)", "Month alone ignores the year", "none"),
 ("rating_group", "08", "negative (1-2), neutral (3), positive (4-5)", "rating", "pd.cut on rating", "Weak sentiment label for H2 and future classification", "Coarse; a 3-star review can be mixed", LEAK_R),
 ("product_review_count", "08", "Reviews per product in the cleaned data", "product_id", "count of rows per product_id", "H3 needs enough reviews per product", "Includes cross-posts; compare with crosspost flags", "none"),
 ("product_min_n_flag", "08", "Product has >= 508 reviews (Week 2 sample-size rule)", "product_review_count", "product_review_count >= 508", "Marks products stable enough to compare (H3)", "Threshold from Week 2 margin-of-error argument", "none"),
 ("brand_review_count", "08", "Reviews per brand in the cleaned data", "brand_name", "count of rows per brand", "Brand-level comparison (H3)", "Dominated by a few brands", "none"),
 ("author_review_count", "08", "Reviews by this reviewer (placeholders excluded)", "author_id", "count of rows per numeric author_id; missing for placeholders", "Identifies prolific reviewers; supports author-grouped splits", "Counts only reviews in this dataset", "none"),
 ("unique_review_flag", "08", "Review counted once after removing non-primary cross-posts", "crossposted_review_flag, crosspost_primary_flag", "not (crossposted and not primary)", "Use to analyse each distinct review once (H1-H3)", "Drops 121,882 variant copies from that view only", "none"),
 ("text_model_eligible", "08", "Review suitable for English text modelling", "has_text, very_short_text_flag, non_latin_text_flag", "has_text and not very short and not non-Latin", "Defines the text-modelling population", "Latin-script non-English reviews are not excluded", "none"),
]


def write_parquet_chunked(df, path, rows=100_000):
    """Write a typed Parquet file in 100,000-row groups (a single to_parquet call needs a full extra copy in memory)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    writer, schema = None, None
    for i in range(0, len(df), rows):
        tbl = pa.Table.from_pandas(df.iloc[i:i + rows], preserve_index=False)
        if writer is None:
            schema = tbl.schema
            writer = pq.ParquetWriter(path, schema, compression="snappy")
        writer.write_table(tbl.cast(schema))
    writer.close()


def run(ctx):
    df, n = ctx["df"], len(ctx["df"])
    S = {}
    df["review_year"] = df.review_date.dt.year.astype("int16")
    df["review_month"] = df.review_date.dt.month.astype("int8")
    df["rating_group"] = pd.cut(df.rating, [0, 2, 3, 5], labels=["negative", "neutral", "positive"])
    pc = df.groupby("product_id")["row_id"].transform("size")
    df["product_review_count"] = pc.astype("int32")
    df["product_min_n_flag"] = df.product_review_count >= MIN_N
    df["brand_review_count"] = df.groupby("brand_name")["row_id"].transform("size").astype("int32")
    ac = df.groupby("author_id")["row_id"].transform("size")
    df["author_review_count"] = ac.where(~df.reviewer_placeholder_flag).astype("Int32")
    df["unique_review_flag"] = ~(df.crossposted_review_flag & ~df.crosspost_primary_flag)
    df["text_model_eligible"] = df.has_text & ~df.very_short_text_flag & ~df.non_latin_text_flag
    log_op(ctx, "08", "Create review_year, review_month, rating_group, product/brand/author counts, unique_review_flag, text_model_eligible", n, n, n, "Features only")

    # ---- order columns: provenance, raw originals, then derived --------------------------------------------
    derived = [c for c in df.columns if c not in PROVENANCE_COLS + RAW_ORIGINAL]
    df = df[PROVENANCE_COLS + RAW_ORIGINAL + derived]
    ctx["df"] = df

    # ---- feature catalogue (documentation generated from the registry + observed values) ------------------------
    cat = pd.DataFrame(FEATURES, columns=["feature", "created_in_step", "purpose", "source_columns", "calculation", "analytical_relevance", "limitation", "leakage_note"])
    def observed(c):
        if c not in df: return "NOT IN DATA"
        s = df[c]
        if s.dtype == bool: return f"True: {int(s.sum()):,}"
        if pd.api.types.is_numeric_dtype(s): return f"min {s.min():g}, median {s.median():g}, max {s.max():g}, missing {int(s.isna().sum()):,}"
        return f"{int(s.nunique()):,} distinct, missing {int(s.isna().sum()):,}"
    cat["observed_in_cleaned_data"] = cat.feature.map(observed)
    cat.to_csv(config.TABLES_DIR / "w3_t13_feature_catalogue.csv", index=False)
    undocumented = sorted(set(derived) - set(cat.feature))
    S["derived_columns"], S["documented_features"], S["undocumented_columns"] = len(derived), len(cat), undocumented

    # ---- flag counts for the dashboard ----------------------------------------------------------------------------
    flag_cols = [c for c in derived if df[c].dtype == bool]
    S["flag_counts"] = {c: int(df[c].sum()) for c in flag_cols}
    S["records_with_any_quality_flag"] = int(df[["repeat_author_product_flag", "reviewer_placeholder_flag", "crossposted_review_flag", "shared_text_multi_author_flag",
                                                    "word_count_outlier_flag", "very_short_text_flag", "non_latin_text_flag", "votes_outlier_flag",
                                                    "price_outlier_flag", "free_product_disclosure_flag", "has_star_phrase", "has_url", "duplicate_review_flag"]].any(axis=1).sum())
    S["rating_group_counts"] = df.rating_group.value_counts().to_dict()
    S["products_meeting_min_n"] = int(df.loc[df.product_min_n_flag, "product_id"].nunique())
    S["unique_review_rows"] = int(df.unique_review_flag.sum())
    S["text_model_eligible_rows"] = int(df.text_model_eligible.sum())

    # ---- write the processed data (raw files are never touched) -----------------------------------------------------
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_rev = config.PROCESSED_DIR / "reviews_clean.parquet"
    write_parquet_chunked(df, out_rev)
    prod = ctx["prod_clean"]
    prod.to_csv(config.PROCESSED_DIR / "products_clean.csv", index=False)
    df.sample(200, random_state=config.SEED).sort_values("row_id").drop(columns=["review_text_tokens"]).to_csv(config.TABLES_DIR / "w3_sample_reviews_clean_200.csv", index=False)
    non_text = [c for c in df.columns if c not in ("review_text", "review_title", "review_text_norm", "review_text_tokens", "review_title_norm", "source_file")]
    S["output_fingerprint_non_text_columns"] = int(pd.util.hash_pandas_object(df[non_text].astype({c: "string" for c in non_text if str(df[c].dtype) == "category"}), index=False).sum() % (2 ** 63))
    S["output_rows"], S["output_columns"] = n, df.shape[1]
    S["output_files"] = {"reviews": str(out_rev), "products": str(config.PROCESSED_DIR / "products_clean.csv")}
    S["output_bytes"] = {k: Path(v).stat().st_size for k, v in S["output_files"].items()}
    ctx["n_output"] = n
    # later steps (figures, validation) read text from the written files, so release the large text columns now
    ctx["df"] = df.drop(columns=["review_text", "review_title", "review_text_norm", "review_title_norm", "review_text_tokens"])
    ctx["stats"]["features"] = S
    pd.DataFrame(ctx["ops"]).to_csv(config.TABLES_DIR / "w3_cleaning_log.csv", index=False)
    write_json(S, config.RESULTS_DIR / "08_feature_engineering.json")
    ctx["log"].info("processed data written: %s rows x %s columns -> %s", f"{n:,}", df.shape[1], out_rev)


from pathlib import Path   # noqa: E402  (used above for output sizes)

if __name__ == "__main__":
    from common import run_standalone
    run_standalone(8)
