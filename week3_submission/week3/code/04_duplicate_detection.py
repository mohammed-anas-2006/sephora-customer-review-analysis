"""STEP 04 - Duplicate detection, flagging and documented removal.

DUPLICATE POLICY (decided before running, applied exactly as written)
  1. EXACT DUPLICATE = two rows identical in all 18 raw columns (everything except the per-file row
     counter 'Unnamed: 0'). They carry no extra information: same reviewer, product, date, rating,
     text and votes. The FIRST copy (lowest row_id) is kept; later copies are removed.
     Every removed row is written, in full, to an audit file together with the row it duplicates.
  2. REPEAT AUTHOR-PRODUCT REVIEW = same author_id and product_id as an earlier review (date order).
     These can be legitimate (a reviewer re-reviews after a reformulation or a second purchase),
     so they are FLAGGED, never removed. Counted BEFORE deduplication (5,525 expected), then the
     remainder after removing exact duplicates (5,301 expected) is reported separately.
  3. PLACEHOLDER REVIEWER ID = author_id that is not purely numeric ('orderGen...', 'dummyUser').
     Flagged, never removed: the review itself is real, only the reviewer identity is not.
  4. REPEATED TEXT = the same normalised text of 8+ words in 2+ different (non-duplicate) rows.
     Split into (a) VARIANT CROSS-POST: one author, 2+ product IDs (e.g. full size and mini of the
     same product) and (b) SHARED TEXT: 2+ different authors. Flagged only; a primary copy is marked
     so analyses can count each cross-posted review once.
"""
import pandas as pd

import config
from common import RAW_KEY_COLS, log_op, write_json


def run(ctx):
    df = ctx["df"]
    n0 = len(df)
    S = {"rows_before": n0}

    # --- placeholder reviewer ids ---------------------------------------------------------
    df["reviewer_placeholder_flag"] = ~df["author_id"].str.fullmatch(r"\d+").fillna(False)
    S["placeholder_rows_before"] = int(df.reviewer_placeholder_flag.sum())

    # --- exact duplicates (value comparison, no hashing) -----------------------------------
    dup_extra = df.duplicated(subset=RAW_KEY_COLS, keep="first")
    dup_any = df.duplicated(subset=RAW_KEY_COLS, keep=False)
    S["exact_duplicate_extra_copies"] = int(dup_extra.sum())
    S["rows_in_duplicate_groups"] = int(dup_any.sum())

    sub = df.loc[dup_any]
    gid = sub.groupby(RAW_KEY_COLS, dropna=False, sort=False).ngroup()
    df["duplicate_group_size"] = 1
    df.loc[dup_any, "duplicate_group_size"] = sub.groupby(gid)["row_id"].transform("size").to_numpy()
    kept_id = sub.groupby(gid)["row_id"].transform("min")
    # the retained copy of each group is marked so analysts know it once had duplicates
    df["duplicate_review_flag"] = dup_any & ~dup_extra
    S["duplicate_groups"] = int(gid.nunique())
    S["group_size_distribution"] = sub.groupby(gid).size().value_counts().sort_index().to_dict()

    # group-level investigation table
    first = sub.assign(group_id=gid.to_numpy(), kept_row_id=kept_id.to_numpy())
    grp = first[first.row_id == first.kept_row_id].copy()
    grp["group_size"] = df.loc[grp.index, "duplicate_group_size"]
    grp["text_excerpt"] = grp.review_text.fillna("<no text>").str.slice(0, 90)
    cols = ["group_id", "group_size", "author_id", "product_id", "review_date", "rating", "source_file", "text_excerpt", "reviewer_placeholder_flag"]
    grp = grp[cols].sort_values(["group_size", "group_id"], ascending=[False, True])
    grp.to_csv(config.TABLES_DIR / "w3_t06_duplicate_groups.csv", index=False)
    S["groups_without_text"] = int((grp.text_excerpt == "<no text>").sum())
    S["distinct_authors_in_duplicate_groups"] = int(grp.author_id.nunique())
    S["distinct_products_in_duplicate_groups"] = int(grp.product_id.nunique())
    S["groups_with_placeholder_author"] = int(grp.reviewer_placeholder_flag.sum())
    S["rating_of_duplicate_groups"] = grp.rating.value_counts().sort_index().to_dict()
    S["largest_group"] = grp.iloc[0][["group_size", "author_id", "product_id", "review_date", "rating", "text_excerpt"]].astype(str).to_dict()
    # same author+product+date+text but NOT identical elsewhere (votes/label differ): 'near' duplicates
    near = df.duplicated(subset=["author_id", "product_id", "submission_time", "review_text"], keep="first") & ~dup_extra
    S["near_duplicates_same_text_date_but_other_fields_differ"] = int(near.sum())

    # --- audit record of rows that will be removed --------------------------------------------
    audit = df.loc[dup_extra, ["row_id", "source_file", "source_row"] + RAW_KEY_COLS].copy()
    audit.insert(3, "kept_row_id", kept_id.loc[audit.index].to_numpy())
    audit.insert(4, "duplicate_group_id", gid.loc[audit.index].to_numpy())
    audit.insert(5, "removal_reason", "exact duplicate of kept_row_id (all 18 raw columns identical)")
    audit.to_csv(config.TABLES_DIR / "w3_duplicate_audit_removed_rows.csv", index=False)
    S["audit_rows_written"] = len(audit)

    # --- repeat author-product reviews, counted BEFORE removal ------------------------------------
    order = df[["author_id", "product_id", "review_date", "row_id"]].sort_values(["review_date", "row_id"])
    occ = order.groupby(["author_id", "product_id"], sort=False).cumcount() + 1
    df["author_product_occurrence"] = occ.reindex(df.index).astype("int16")
    df["repeat_author_product_flag"] = df["author_product_occurrence"] > 1
    S["repeat_flagged_before_dedup"] = int(df.repeat_author_product_flag.sum())
    S["repeat_flag_overlap_exact_duplicate"] = int((df.repeat_author_product_flag & dup_extra).sum())
    S["repeat_flag_overlap_placeholder"] = int((df.repeat_author_product_flag & df.reviewer_placeholder_flag).sum())
    log_op(ctx, "04", "Flag repeat author-product reviews (before deduplication)", S["repeat_flagged_before_dedup"], n0, n0,
           "Flagged, not removed")
    log_op(ctx, "04", "Flag placeholder reviewer IDs", S["placeholder_rows_before"], n0, n0, "Flagged, not removed")

    # --- remove exact duplicates --------------------------------------------------------------------
    df = df.loc[~dup_extra].reset_index(drop=True)
    ctx["df"] = df
    n1 = len(df)
    log_op(ctx, "04", "Remove exact duplicate rows (keep first copy); full audit file written", S["exact_duplicate_extra_copies"], n0, n1,
           "w3_duplicate_audit_removed_rows.csv")
    S["rows_after"] = n1
    S["repeat_flagged_after_dedup"] = int(df.repeat_author_product_flag.sum())
    S["placeholder_rows_after"] = int(df.reviewer_placeholder_flag.sum())
    S["exact_duplicates_remaining"] = int(df.duplicated(subset=RAW_KEY_COLS).sum())

    # --- repeated review TEXT (flag only), on the de-duplicated data ------------------------------------
    # Finding from the data: most repeated 8+ word texts are NOT copy-paste by different people. They are
    # one reviewer's identical review posted the same day under several product IDs of the same brand
    # (full size, mini, jumbo, set). These "variant cross-posts" inflate review counts per product and
    # break the independence of observations, so they are flagged and a primary copy is marked.
    pieces = []
    for i in range(0, len(df), 100_000):          # chunked: keeps temporary copies small on a 4 GB machine
        nm = df.review_text.iloc[i:i + 100_000].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
        pieces.append(nm.where(nm.str.count(r"\S+") >= 8))
    cand = pd.concat(pieces)
    del pieces
    rep = cand.notna() & cand.duplicated(keep=False)
    tmp = df.loc[rep, ["row_id", "author_id", "product_id"]].assign(_t=cand[rep])
    g = tmp.groupby("_t")
    n_auth, n_prod, n_rows = g["author_id"].transform("nunique"), g["product_id"].transform("nunique"), g["row_id"].transform("size")
    first_id = g["row_id"].transform("min")
    cross = (n_auth == 1) & (n_prod > 1)
    ix_cross, ix_multi = tmp.index[cross.to_numpy()], tmp.index[(n_auth > 1).to_numpy()]
    df["crossposted_review_flag"] = False
    df.loc[ix_cross, "crossposted_review_flag"] = True
    df["crosspost_group_size"] = 1
    df.loc[ix_cross, "crosspost_group_size"] = n_rows[cross].to_numpy()
    df["crosspost_primary_flag"] = df.crossposted_review_flag & df.row_id.isin(first_id[cross].unique())
    df["shared_text_multi_author_flag"] = False
    df.loc[ix_multi, "shared_text_multi_author_flag"] = True
    df["templated_text_flag"] = rep
    nonprimary = df.crossposted_review_flag & ~df.crosspost_primary_flag
    S["repeated_text_rows"] = int(rep.sum())
    S["crossposted_rows"] = int(df.crossposted_review_flag.sum())
    S["crosspost_groups"] = int(df.loc[df.crosspost_primary_flag].shape[0])
    S["crosspost_non_primary_rows"] = int(nonprimary.sum())
    S["crosspost_same_day_share_pct"] = round(float(100 * (tmp.loc[cross].assign(d=df.loc[ix_cross, "review_date"]).groupby("_t")["d"].nunique() == 1).mean()), 2)
    S["crosspost_same_brand_share_pct"] = round(float(100 * (df.loc[ix_cross].assign(_t=cand[ix_cross]).groupby("_t")["brand_name"].nunique() == 1).mean()), 2)
    S["crosspost_group_size_distribution"] = df.loc[df.crosspost_primary_flag, "crosspost_group_size"].value_counts().sort_index().head(8).to_dict()
    S["crosspost_products_affected"] = int(df.loc[df.crossposted_review_flag, "product_id"].nunique())
    S["shared_text_multi_author_rows"] = int(df.shared_text_multi_author_flag.sum())
    S["shared_text_multi_author_texts"] = int((g["author_id"].nunique() > 1).sum())
    uniq = df.loc[~nonprimary]
    S["impact_mean_rating_all"] = round(float(df.rating.mean()), 4)
    S["impact_mean_rating_without_nonprimary_crossposts"] = round(float(uniq.rating.mean()), 4)
    S["impact_rec_rate_all_pct"] = round(float(100 * df.is_recommended.mean()), 3)
    S["impact_rec_rate_without_nonprimary_pct"] = round(float(100 * uniq.is_recommended.mean()), 3)
    top = df.loc[rep].assign(_t=cand[rep]).groupby("_t").size().sort_values(ascending=False).head(8)
    S["repeated_text_top"] = {k[:100]: int(v) for k, v in top.items()}
    # example table for the report: 3 cross-posted groups (product names show the size variants)
    gid3 = tmp[cross].groupby("_t").size().sort_values().index[len(tmp[cross].groupby("_t")) // 2: len(tmp[cross].groupby("_t")) // 2 + 3]
    exr = df.loc[ix_cross].assign(_t=cand[ix_cross])
    exr = exr[exr._t.isin(gid3)].sort_values(["_t", "row_id"])[["author_id", "product_id", "product_name", "brand_name", "review_date", "rating"]]
    exr.to_csv(config.TABLES_DIR / "w3_t06b_crosspost_examples.csv", index=False)
    log_op(ctx, "04", "Flag variant cross-posted reviews (same author, same text, 2+ product IDs); mark primary copy",
           S["crossposted_rows"], n1, n1, "Flagged, not removed; %d non-primary copies" % S["crosspost_non_primary_rows"])
    log_op(ctx, "04", "Flag repeated text shared by different authors", S["shared_text_multi_author_rows"], n1, n1, "Flagged, not removed")

    ctx["stats"]["duplicates"] = S
    write_json(S, config.RESULTS_DIR / "04_duplicate_detection.json")
    ctx["log"].info("duplicates: %d extra copies in %d groups removed; repeat flags %d -> %d after dedup",
                    S["exact_duplicate_extra_copies"], S["duplicate_groups"], S["repeat_flagged_before_dedup"], S["repeat_flagged_after_dedup"])


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(4)
