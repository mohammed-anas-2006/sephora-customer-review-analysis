"""STEP 06 - Standardisation of labels, names, dates and the product catalogue.

Principles
  * Originals are never overwritten: every standardised value goes to a new '*_std' column.
  * A merge needs a reason. 'Grey' -> 'gray' is a spelling variant of one word (lexical equivalence).
    'brown' vs 'brunette' are different words (a colour vs a hair-style descriptor), so they are only
    merged if the data show they behave as one label; the test is below and the result is recorded.
  * 'notSureST' is not a skin tone but an answer meaning "not sure": it becomes missing in the
    standardised column and is flagged.
"""
import ast
import warnings

import numpy as np
import pandas as pd

import config
from common import log_op, write_json

VARIANT_MAP = {"eye_color": {"Grey": "gray"}}          # lexical variants only
UNSURE_MAP = {"skin_tone": ["notSureST"]}              # non-answers -> missing in *_std


def tv_distance(a: pd.Series, b: pd.Series) -> float:
    """Total variation distance between the category distributions of a and b (0 = identical, 1 = disjoint)."""
    p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
    idx = p.index.union(q.index)
    return float(0.5 * (p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())


def split_ingredients(text: str) -> list:
    """Split on commas that are not inside parentheses (ingredient lists contain '(Fragrance), ...')."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "("
        depth -= ch == ")" and depth > 0
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_listlike(x):
    """Catalogue list columns are stored as the text of a Python list: \"['a, b']\"."""
    if pd.isna(x):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)   # some ingredient strings contain stray backslashes
            v = ast.literal_eval(x)
        return [str(i) for i in v] if isinstance(v, (list, tuple)) else [str(v)]
    except (ValueError, SyntaxError):
        return None


def run(ctx):
    df, n = ctx["df"], len(ctx["df"])
    S, rows = {}, []

    # ---- 1. label columns -----------------------------------------------------------------------------
    for c in config.LABEL_COLS:
        s = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
        changed_ws = int((s.notna() & (s != df[c])).sum())
        s = s.replace(VARIANT_MAP.get(c, {}))
        changed_variant = int((df[c].notna() & (s != df[c]) & s.notna()).sum()) - changed_ws
        unsure = df[c].isin(UNSURE_MAP.get(c, []))
        s = s.mask(unsure)
        df[f"{c}_std"] = s
        rows.append({"column": c, "distinct_raw": int(df[c].nunique()), "distinct_std": int(s.nunique()),
                     "rows_whitespace_fixed": changed_ws, "rows_variant_merged": changed_variant, "rows_set_missing_as_non_answer": int(unsure.sum()),
                     "rule": (str(VARIANT_MAP.get(c, "")) + " " + (f"{UNSURE_MAP.get(c)} -> missing" if c in UNSURE_MAP else "")).strip() or "trim/collapse spaces only"})
    df["skin_tone_unsure_flag"] = df.skin_tone.isin(UNSURE_MAP["skin_tone"])
    log_op(ctx, "06", "Merge spelling variant eye_color 'Grey' -> 'gray' in eye_color_std", int((df.eye_color == "Grey").sum()), n, n, "Original eye_color preserved")
    log_op(ctx, "06", "Set skin_tone 'notSureST' to missing in skin_tone_std (+ flag)", int(df.skin_tone_unsure_flag.sum()), n, n, "Original skin_tone preserved")

    # ---- 2. evidence: label usage over time, and the brown / brunette test ------------------------------------
    yr = df.review_date.dt.year
    usage = pd.concat({"eye_color=Grey": (df.eye_color == "Grey").groupby(yr).sum(), "eye_color=gray": (df.eye_color == "gray").groupby(yr).sum(),
                       "hair_color=brown": (df.hair_color == "brown").groupby(yr).sum(), "hair_color=brunette": (df.hair_color == "brunette").groupby(yr).sum()}, axis=1)
    usage.to_csv(config.TABLES_DIR / "w3_t11b_label_year_usage.csv")
    def span(col):
        nz = usage[col][usage[col] > 0]
        return int(nz.index.min()), int(nz.index.max())
    S["label_year_span"] = {c: span(c) for c in usage.columns}
    both = ((usage["eye_color=Grey"] > 0) & (usage["eye_color=gray"] > 0)).sum()
    S["grey_gray_years_both_used"] = int(both)
    S["grey_share_of_grey_gray_by_year_pct"] = (100 * usage["eye_color=Grey"] / (usage["eye_color=Grey"] + usage["eye_color=gray"])).round(1).fillna(-1).to_dict()

    hb, hr = df[df.hair_color == "brown"], df[df.hair_color == "brunette"]
    rng = np.random.default_rng(config.SEED)
    idx = rng.permutation(len(hb))
    half = len(hb) // 2
    base = {}
    for col in ("eye_color", "skin_tone", "skin_type"):
        a, b = hb.iloc[idx[:half]][col].dropna(), hb.iloc[idx[half:]][col].dropna()
        base[col] = tv_distance(a, b)       # noise floor: two random halves of the SAME label
    ev = {"n_brown": len(hb), "n_brunette": len(hr)}
    for col in ("eye_color", "skin_tone", "skin_type"):
        ev[f"tv_brown_vs_brunette_{col}"] = round(tv_distance(hb[col].dropna(), hr[col].dropna()), 4)
        ev[f"tv_noise_floor_brown_halves_{col}"] = round(base[col], 4)
    ev["tv_brown_vs_black_eye_color"] = round(tv_distance(hb.eye_color.dropna(), df[df.hair_color == "black"].eye_color.dropna()), 4)
    ev["mean_rating_brown"], ev["mean_rating_brunette"] = round(float(hb.rating.mean()), 4), round(float(hr.rating.mean()), 4)
    ev["brunette_years_used"] = int((usage["hair_color=brunette"] > 0).sum())
    ev["brown_years_used"] = int((usage["hair_color=brown"] > 0).sum())
    ev["brunette_share_of_brown_plus_brunette_pct_by_year"] = (100 * usage["hair_color=brunette"] / (usage["hair_color=brown"] + usage["hair_color=brunette"])).round(2).fillna(-1).to_dict()
    # decision rule: merge only if profiles are indistinguishable (TV <= 2x noise floor on all three) AND the labels are not used side by side
    indistinct = all(ev[f"tv_brown_vs_brunette_{c}"] <= 2 * max(base[c], 1e-9) for c in ("eye_color", "skin_tone", "skin_type"))
    side_by_side = ev["brunette_years_used"] > 1 and bool(((usage["hair_color=brown"] > 0) & (usage["hair_color=brunette"] > 0)).sum() > 1)
    ev["decision"] = "MERGE" if (indistinct and not side_by_side) else "KEEP SEPARATE"
    ev["decision_reason"] = (f"profiles {'indistinguishable' if indistinct else 'distinguishable'} (TV vs 2x noise floor); labels {'used side by side' if side_by_side else 'not used side by side'} in "
                             f"{int(((usage['hair_color=brown'] > 0) & (usage['hair_color=brunette'] > 0)).sum())} calendar years")
    S["brown_brunette"] = ev
    pd.Series(ev).to_csv(config.TABLES_DIR / "w3_t11c_brown_brunette_evidence.csv", header=["value"])
    log_op(ctx, "06", f"Hair colour 'brown' vs 'brunette': {ev['decision']} (hair_color_std keeps both)", len(hr), n, n, ev["decision_reason"])

    # ---- 3. product / brand names ---------------------------------------------------------------------------------
    pn = df.product_name.str.replace(r"\s+", " ", regex=True).str.strip()
    df["product_name_std"] = pn
    chg = pn != df.product_name
    S["product_name_rows_changed"] = int(chg.sum())
    S["product_names_distinct_changed"] = int(df.loc[chg, "product_name"].nunique())
    S["product_names_distinct_raw"], S["product_names_distinct_std"] = int(df.product_name.nunique()), int(pn.nunique())
    S["product_name_examples"] = df.loc[chg, "product_name"].drop_duplicates().head(3).tolist()
    cat = ctx["prod"].set_index("product_id")
    cn = cat.product_name.reindex(df.product_id)
    S["review_vs_catalogue_name_exact_mismatch_rows"] = int((cn.to_numpy() != df.product_name.to_numpy()).sum())
    S["review_vs_catalogue_name_mismatch_after_whitespace_fix_rows"] = int((cat.product_name.str.replace(r"\s+", " ", regex=True).str.strip().reindex(df.product_id).to_numpy() != pn.to_numpy()).sum())
    S["review_vs_catalogue_brand_mismatch_rows"] = int((cat.brand_name.reindex(df.product_id).to_numpy() != df.brand_name.to_numpy()).sum())
    S["names_shared_by_multiple_ids_std"] = int((df.groupby("product_name_std").product_id.nunique() > 1).sum())
    log_op(ctx, "06", "Collapse repeated spaces in product_name -> product_name_std", S["product_name_rows_changed"], n, n, "product_id remains the key")

    # ---- 4. dates -------------------------------------------------------------------------------------------------
    S["date_strings_matching_yyyy_mm_dd"] = int(df.submission_time.str.fullmatch(r"\d{4}-\d{2}-\d{2}").sum())
    S["date_strings_not_matching"] = int(n - S["date_strings_matching_yyyy_mm_dd"])
    S["date_range"] = [str(df.review_date.min().date()), str(df.review_date.max().date())]
    S["dates_before_2008_or_after_2023"] = int(((df.review_date < "2008-01-01") | (df.review_date > "2023-12-31")).sum())

    # ---- 5. catalogue ---------------------------------------------------------------------------------------------
    p = ctx["prod"].copy()
    reviewed = set(df.product_id)
    drop_cols = ["sale_price_usd", "value_price_usd", "variation_desc", "child_max_price", "child_min_price", "child_count"]
    out = p.drop(columns=drop_cols).rename(columns={"rating": "catalogue_rating", "reviews": "catalogue_review_count"})
    out["product_name_std"] = out.product_name.str.replace(r"\s+", " ", regex=True).str.strip()
    ing = out.ingredients.map(parse_listlike)
    S["ingredients_unparseable"] = int((out.ingredients.notna() & ing.isna()).sum())
    out["ingredients_clean"] = ing.map(lambda v: " ".join(v) if v else np.nan)
    out["n_ingredients"] = out.ingredients_clean.map(lambda t: len(split_ingredients(t)) if isinstance(t, str) else np.nan).astype("Int32")
    hl = out.highlights.map(parse_listlike)
    out["n_highlights"] = hl.map(lambda v: len(v) if v else np.nan).astype("Int32")
    out["has_ingredients"] = out.ingredients_clean.notna()
    out["has_reviews_in_data"] = out.product_id.isin(reviewed)
    out = out.drop(columns=["ingredients", "highlights"])
    for c in ("primary_category", "secondary_category", "tertiary_category"):
        s = out[c].dropna()
        S[f"catalogue_{c}_distinct_raw_vs_casefold"] = [int(s.nunique()), int(s.str.strip().str.casefold().nunique())]
    S["catalogue_rows"], S["catalogue_columns_kept"], S["catalogue_columns_dropped"] = len(out), out.shape[1], drop_cols
    S["catalogue_sparse_dropped_missing_pct"] = {c: round(float(100 * p[c].isna().mean()), 2) for c in drop_cols}
    S["catalogue_ingredient_count_median"] = float(out.n_ingredients.median())
    ctx["prod_clean"] = out
    log_op(ctx, "06", "Clean catalogue: drop 6 sparse columns, parse ingredient/highlight lists, add n_ingredients, n_highlights", len(out), len(p), len(out),
           "Rows unchanged; missing catalogue values not imputed")

    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "w3_t11_standardization.csv", index=False)
    ctx["stats"]["standardization"] = S
    write_json(S, config.RESULTS_DIR / "06_data_standardization.json")


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(6)
