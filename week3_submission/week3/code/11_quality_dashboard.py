"""STEP 11 - Data-quality dashboard: figures and summary table built ONLY from the pipeline's real results.

run(ctx)             -> figures 1-9 and the dashboard table (before validation)
render_scorecard(ctx)-> figure 10 and the final dashboard table including the validation status (called by step 09)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config

sns.set_theme(style="whitegrid", context="talk", font_scale=0.72)
C = {"before": "#9aa5b1", "after": "#1f6f8b", "warn": "#d1495b", "ok": "#3a9d5d", "accent": "#edae49"}


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _fmt(x):
    return f"{int(x):,}"


def fig_missing(ctx):
    df, before = ctx["df"], ctx["stats"]["missing_before"]
    after = {"is_recommended": df.is_recommended.isna().sum(), "helpfulness": df.helpfulness.isna().sum(), "review_text": (~df.has_text).sum(), "review_title": (~df.has_title).sum()}
    for c in config.LABEL_COLS:
        after[c] = df[c].isna().sum()
    cols = [c for c in after]
    t = pd.DataFrame({"before cleaning (raw)": [before[c] for c in cols], "after cleaning": [after[c] for c in cols]}, index=cols).sort_values("before cleaning (raw)")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    t.plot.barh(ax=ax, color=[C["before"], C["after"]], width=0.75)
    for p in ax.patches:
        ax.text(p.get_width() + 4000, p.get_y() + p.get_height() / 2, _fmt(p.get_width()), va="center", fontsize=9)
    ax.set_xlim(0, t.values.max() * 1.18)
    ax.set_xlabel("Number of missing values (rows)")
    ax.set_title("Missing values before and after cleaning\nNothing was imputed: the small drop comes only from the 224 removed duplicate rows", fontsize=13)
    ax.legend(loc="lower right")
    _save(fig, "w3_fig01_missing_before_after.png")


def fig_duplicates(ctx):
    D = ctx["stats"]["duplicates"]
    aud = pd.read_csv(config.TABLES_DIR / "w3_t06_duplicate_groups.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    cats = ["Exact duplicate rows\n(REMOVED)", "Repeat author-product\nreviews (FLAGGED)", "Variant cross-posts,\nnon-primary (FLAGGED)"]
    bef = [D["exact_duplicate_extra_copies"], D["repeat_flagged_before_dedup"], D["crosspost_non_primary_rows"]]
    aft = [D["exact_duplicates_remaining"], D["repeat_flagged_after_dedup"], D["crosspost_non_primary_rows"]]
    x = np.arange(3)
    a.bar(x - 0.2, bef, 0.4, color=C["before"], label="before deduplication")
    a.bar(x + 0.2, [max(v, 0.8) for v in aft], 0.4, color=C["after"], label="after deduplication")
    for i in range(3):
        a.text(x[i] - 0.2, bef[i] * 1.15, _fmt(bef[i]), ha="center", fontsize=9)
        a.text(x[i] + 0.2, max(aft[i], 0.8) * 1.15, _fmt(aft[i]), ha="center", fontsize=9)
    a.set_yscale("log"); a.set_ylim(0.5, 1e6); a.set_xticks(x); a.set_xticklabels(cats, fontsize=9)
    a.set_ylabel("Records (log scale)"); a.legend(loc="upper left", fontsize=9)
    a.set_title("Duplicate records before and after cleaning", fontsize=12)
    sizes = aud.group_size.value_counts().sort_index()
    b.bar(sizes.index.astype(str), sizes.values, color=C["accent"])
    for i, v in enumerate(sizes.values): b.text(i, v + 1.5, str(v), ha="center", fontsize=9)
    b.set_xlabel("Copies of the same review inside one exact-duplicate group"); b.set_ylabel("Number of groups")
    b.set_title(f"{D['duplicate_groups']} exact-duplicate groups ({D['exact_duplicate_extra_copies']} extra copies)", fontsize=12)
    fig.suptitle("Exact duplicates are removed (audit file kept); repeats and cross-posts are only flagged", fontsize=13, y=1.02)
    _save(fig, "w3_fig02_duplicates_before_after.png")


def fig_ratings(ctx):
    df = ctx["df"]
    aud = pd.read_csv(config.TABLES_DIR / "w3_duplicate_audit_removed_rows.csv")
    after = df.rating.value_counts().sort_index()
    before = after.add(aud.rating.value_counts().sort_index(), fill_value=0)
    t = pd.DataFrame({"before": 100 * before / before.sum(), "after": 100 * after / after.sum()})
    fig, ax = plt.subplots(figsize=(9, 5.2))
    t.plot.bar(ax=ax, color=[C["before"], C["after"]], width=0.75, rot=0)
    for i, (b, a) in enumerate(zip(t.before, t.after)):
        ax.text(i + 0.18, a + 1, f"{a:.1f}%\n({int(after.iloc[i]):,})", ha="center", fontsize=8.5)
    ax.set_xlabel("Star rating"); ax.set_ylabel("Share of reviews (%)"); ax.set_ylim(0, t.values.max() * 1.25)
    ax.set_title(f"Rating distribution: strongly skewed toward 5 stars\n(1-2 stars = {100 * (after.loc[1] + after.loc[2]) / after.sum():.1f}% of reviews; removal of duplicates changes shares by < 0.01 points)", fontsize=12)
    ax.legend(["before deduplication", "after deduplication"])
    _save(fig, "w3_fig03_rating_distribution.png")


def fig_outliers(ctx):
    df, O = ctx["df"], ctx["stats"]["outliers"]
    summ = pd.read_csv(config.TABLES_DIR / "w3_t09_outlier_summary.csv")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    wc = df.word_count.dropna().astype(float)
    ax[0, 0].hist(np.log10(wc.clip(lower=1)), bins=60, color=C["after"])
    for v, lab, col in ((208, "raw-scale fence 208 words", C["accent"]), (O["word_count_log_extreme_fence"], f"log-scale fence {O['word_count_log_extreme_fence']:.0f} words", C["warn"])):
        ax[0, 0].axvline(np.log10(v), color=col, ls="--", label=lab)
    ax[0, 0].set_xlabel("Review length (words, log10 scale)"); ax[0, 0].set_ylabel("Reviews"); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title(f"Review length: {O['word_count_outliers_flagged']} flagged (log) vs {summ.loc[1, 'n_above_raw_extreme']:,} (raw fence)", fontsize=11)
    v = df.loc[df.has_votes, "total_feedback_count"].astype(float)
    ax[0, 1].hist(np.log10(v), bins=60, color=C["after"])
    ax[0, 1].axvline(np.log10(O["votes_log_extreme_fence"]), color=C["warn"], ls="--", label=f"log-scale fence {O['votes_log_extreme_fence']:.0f} votes")
    ax[0, 1].set_xlabel("Helpfulness votes per review (log10, reviews with >= 1 vote)"); ax[0, 1].set_ylabel("Reviews"); ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title(f"Votes: {O['votes_outliers_flagged']} flagged viral reviews (max {O['votes_max']:,})", fontsize=11)
    pr = df.drop_duplicates("product_id").price_usd
    ax[1, 0].hist(np.log10(pr), bins=40, color=C["after"])
    ax[1, 0].axvline(np.log10(O["price_raw_extreme_fence"]), color=C["accent"], ls="--", label=f"raw-scale fence ${O['price_raw_extreme_fence']:.0f}")
    ax[1, 0].axvline(np.log10(O["price_log_extreme_fence"]), color=C["warn"], ls="--", label=f"log-scale fence ${O['price_log_extreme_fence']:.0f}")
    ax[1, 0].set_xlabel("Product price (USD, log10 scale)"); ax[1, 0].set_ylabel("Products"); ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title(f"Price: {O['price_outlier_products']} product above log fence (max ${O['price_max']:,.0f})", fontsize=11)
    s = summ.set_index("variable")[["n_above_raw_extreme", "n_above_log_extreme"]].rename(index=lambda x: x.split(" (")[0])
    s.plot.barh(ax=ax[1, 1], color=[C["accent"], C["warn"]], width=0.75)
    ax[1, 1].set_xscale("symlog"); ax[1, 1].set_xlabel("Observations above extreme fence (symlog)")
    ax[1, 1].legend(["raw-scale IQR fence", "log-scale IQR fence (used)"], fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[1, 1].set_ylabel("")
    ax[1, 1].set_title("Why the log-scale fence: raw fences flag normal tail values", fontsize=11)
    fig.suptitle("Outlier investigation (Tukey fences, k = 3): extreme values were verified as genuine and retained, none removed", fontsize=13, y=1.0)
    fig.tight_layout()
    _save(fig, "w3_fig04_outlier_analysis.png")


def fig_standardization(ctx):
    use = pd.read_csv(config.TABLES_DIR / "w3_t11b_label_year_usage.csv", index_col=0)
    ev = ctx["stats"]["standardization"]["brown_brunette"]
    df = ctx["df"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    u = use.loc[2012:, ["eye_color=Grey", "eye_color=gray"]]
    u.plot(ax=ax[0], marker="o", color=[C["before"], C["after"]])
    ax[0].set_ylabel("Reviews using the label"); ax[0].set_xlabel("Review year"); ax[0].set_title("eye_color 'Grey' vs 'gray': one colour, label drift\n(by 2023 'gray' replaces 'Grey')", fontsize=11)
    g = pd.DataFrame({"before (raw eye_color)": [int((df.eye_color == "Grey").sum()), int((df.eye_color == "gray").sum())],
                      "after (eye_color_std)": [int((df.eye_color_std == "Grey").sum()), int((df.eye_color_std == "gray").sum())]}, index=["Grey", "gray"])
    g.plot.bar(ax=ax[1], color=[C["before"], C["after"]], rot=0, width=0.7)
    for p in ax[1].patches:
        ax[1].text(p.get_x() + p.get_width() / 2, p.get_height() + 80, f"{int(p.get_height()):,}", ha="center", fontsize=9)
    ax[1].set_ylim(0, g.values.max() * 1.15); ax[1].set_ylabel("Reviews"); ax[1].set_title("'Grey' (4,859) merged into 'gray' -> 5,480 in eye_color_std", fontsize=11)
    m = pd.DataFrame({"brown vs brunette": [ev["tv_brown_vs_brunette_eye_color"], ev["tv_brown_vs_brunette_skin_tone"], ev["tv_brown_vs_brunette_skin_type"]],
                      "noise floor (brown split in two halves)": [ev["tv_noise_floor_brown_halves_eye_color"], ev["tv_noise_floor_brown_halves_skin_tone"], ev["tv_noise_floor_brown_halves_skin_type"]]}, index=["eye colour", "skin tone", "skin type"])
    m.plot.bar(ax=ax[2], color=[C["warn"], C["before"]], rot=0)
    ax[2].set_yscale("log"); ax[2].set_ylabel("Total variation distance (log scale)")
    ax[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax[2].set_title("'brown' vs 'brunette' are NOT interchangeable\n(profiles differ far beyond noise -> kept separate)", fontsize=11)
    fig.suptitle("Category standardisation: merge only with evidence; originals are preserved", fontsize=13, y=1.03)
    fig.tight_layout()
    _save(fig, "w3_fig05_category_standardization.png")


def fig_text_length(ctx):
    df = ctx["df"]
    d = df.loc[df.has_text]
    bins = np.arange(0, 301, 5)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for col, lab, c in (("word_count", "original text (whitespace words)", C["before"]), ("n_tokens_norm", "after normalisation", C["after"]), ("n_tokens_clean", "after stop-word removal", C["accent"])):
        ax.hist(d[col].dropna().astype(float).clip(upper=300), bins=bins, alpha=0.65, label=f"{lab}: median {d[col].median():.0f}", color=c)
    ax.set_yscale("log"); ax.set_xlabel("Words per review (clipped at 300 for display)"); ax.set_ylabel("Reviews (log scale)")
    ax.set_title("Review text length before and after text preprocessing\n(stop-word removal halves the tokens while keeping negations and skincare terms)", fontsize=12)
    ax.legend(fontsize=9)
    _save(fig, "w3_fig06_text_length_distribution.png")


def fig_recommendation_era(ctx):
    t = pd.read_csv(config.TABLES_DIR / "w3_t05_missing_by_year.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    cols = [C["warn"] if v > 50 else (C["accent"] if v > 1 else C["ok"]) for v in t.rec_missing_pct]
    ax.bar(t.index.astype(str), t.rec_missing_pct, color=cols)
    for i, v in enumerate(t.rec_missing_pct): ax.text(i, v + 1.5, f"{v:.0f}%" if v >= 1 else f"{v:.2f}%", ha="center", fontsize=8.5)
    ax.set_ylabel("is_recommended blank (% of reviews that year)"); ax.set_xlabel("Review year"); ax.set_ylim(0, 112)
    ax.set_title("is_recommended is structurally missing before 2017 -> flagged, never imputed", fontsize=12)
    _save(fig, "w3_fig07_recommendation_missing_by_year.png")


def fig_crosspost(ctx):
    D = ctx["stats"]["duplicates"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    gs = pd.Series(D["crosspost_group_size_distribution"])
    a.bar(gs.index.astype(str), gs.values, color=C["after"]); a.set_yscale("log")
    for i, v in enumerate(gs.values): a.text(i, v * 1.15, f"{v:,}", ha="center", fontsize=8.5)
    a.set_xlabel("Product IDs carrying the same review (e.g. full size + mini)"); a.set_ylabel("Cross-posted reviews (log scale)")
    a.set_title(f"{D['crosspost_groups']:,} reviews posted under 2+ product IDs\n({D['crosspost_same_day_share_pct']}% same day, {D['crosspost_same_brand_share_pct']}% same brand)", fontsize=11)
    m = pd.DataFrame({"all reviews": [D["impact_mean_rating_all"], D["impact_rec_rate_all_pct"] / 20], "each review counted once": [D["impact_mean_rating_without_nonprimary_crossposts"], D["impact_rec_rate_without_nonprimary_pct"] / 20]}, index=["mean rating", "recommend rate (% / 20)"])
    m.plot.bar(ax=b, color=[C["before"], C["after"]], rot=0); b.set_ylim(3.9, 4.35)
    for p in b.patches: b.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.01, f"{p.get_height():.3f}", ha="center", fontsize=8.5)
    b.set_title("Effect on headline measures is small but not zero", fontsize=11)
    fig.suptitle("Variant cross-posting: a beauty-specific duplicate pattern that exact-duplicate removal cannot see", fontsize=13, y=1.03)
    _save(fig, "w3_fig08_variant_crossposting.png")


def fig_flowchart(ctx):
    S = ctx["stats"]
    D, M, T = S["duplicates"], S["missing"], S["text"]
    steps = [
        ("RAW DATA (read-only)", "5 review CSVs + product_info.csv", "Original files are never modified; SHA-256 manifest proves it"),
        ("01  Inspect and verify", "Recompute every earlier statistic", "44 of 44 Week 1/2 figures reproduced from the raw files"),
        ("02  Missing-value analysis", f"{M['total_missing_cells_raw']:,} missing cells in 8 columns", "Decide per column: structural, undefined, optional or random"),
        ("03  Missing-value handling", "Flags only; 0 values imputed", "Blank recommendations pre-2017 are not opinions; no votes -> helpfulness undefined"),
        ("04  Duplicates", f"{D['exact_duplicate_extra_copies']} exact copies removed; flag repeats, cross-posts, placeholders", "Exact copies add no information; repeats may be legitimate -> flag"),
        ("05  Outliers (IQR)", "Investigate, then flag; remove 0", "Extremes verified as genuine long reviews, viral votes, luxury prices"),
        ("06  Standardisation", "*_std columns; Grey -> gray; brown/brunette kept", "Merge only on evidence; originals preserved"),
        ("07  Text preprocessing", f"HTML/URL/accents/contractions/star phrases; {T['stopword_list_custom_size']}-word stop list", f"Negations kept: {T['negation_retained_custom_pipeline_pct']:.0f}% vs {T['negation_retained_default_pipeline_pct']:.1f}% with library default"),
        ("08  Features + write outputs", "Typed Parquet, product table, feature catalogue", "Every derived column documented with leakage note"),
        ("11  Figures and dashboard", "Quality tables and figures from real results", "Evidence for the report"),
        ("09  Automated validation", "PASS / FAIL / WARNING / NOT TESTED", "Checks the written files against the raw CSVs"),
    ]
    fig, ax = plt.subplots(figsize=(13, 15.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, len(steps) * 1.4 + 0.6); ax.axis("off")
    for i, (t, w, why) in enumerate(steps):
        y = (len(steps) - 1 - i) * 1.4 + 0.5
        color = "#d8e7ee" if 0 < i < len(steps) - 1 else ("#e9ecef" if i == 0 else "#dff0e3")
        ax.add_patch(FancyBboxPatch((0.2, y), 6.3, 1.0, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color, ec="#1f6f8b", lw=1.6))
        ax.text(0.45, y + 0.68, t, fontsize=12.5, fontweight="bold", va="center")
        ax.text(0.45, y + 0.28, w, fontsize=9.6, va="center", wrap=True)
        ax.text(6.9, y + 0.5, "Why: " + why, fontsize=10, va="center", style="italic", color="#33414d", wrap=True)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((3.35, y), (3.35, y - 0.38), arrowstyle="-|>", mutation_scale=18, color="#1f6f8b", lw=1.6))
    ax.set_title("Week 3 preprocessing pipeline: steps and the reason for each", fontsize=15, fontweight="bold", y=0.995)
    _save(fig, "w3_fig09_preprocessing_flowchart.png")


def build_dashboard(ctx, status=None):
    S, df = ctx["stats"], ctx["df"]
    D = S["duplicates"]
    aud = pd.read_csv(config.TABLES_DIR / "w3_duplicate_audit_removed_rows.csv")
    after_missing = int(df.is_recommended.isna().sum() + df.helpfulness.isna().sum() + (~df.has_text).sum() + (~df.has_title).sum() + df[config.LABEL_COLS].isna().sum().sum())
    flagged = S["features"]["records_with_any_quality_flag"]
    inv = S["outliers"]["invalid_records_removed"]
    rows = [("Total input records", ctx["n_input"]), ("Total output records", ctx["n_output"]),
            ("Missing values detected (cells, 8 columns)", S["missing"]["total_missing_cells_raw"]), ("Missing values after cleaning (cells)", after_missing),
            ("Missing values imputed", S["missing_handling"]["imputed_cells"]),
            ("Exact duplicate records detected (extra copies)", D["exact_duplicate_extra_copies"]), ("Rows in exact-duplicate groups", D["rows_in_duplicate_groups"]),
            ("Repeat author-product reviews flagged (before dedup)", D["repeat_flagged_before_dedup"]), ("Repeat author-product reviews flagged (after dedup)", D["repeat_flagged_after_dedup"]),
            ("Variant cross-posted reviews flagged", D["crossposted_rows"]), ("Placeholder reviewer-ID rows flagged", D["placeholder_rows_after"]),
            ("Invalid values detected", inv), ("Records retained", ctx["n_output"]), ("Records removed", len(aud)),
            ("Records carrying at least one quality flag", flagged), ("Cleaning operations logged", len(ctx["ops"])),
            ("Final validation status", status or "pending")]
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(config.TABLES_DIR / "w3_t15_quality_dashboard.csv", index=False)
    return rows


def render_scorecard(ctx):
    counts = ctx.get("validation_counts", {})
    status = "PASS %d | WARNING %d | NOT TESTED %d | FAIL %d" % tuple(counts.get(k, 0) for k in ("PASS", "WARNING", "NOT TESTED", "FAIL")) if counts else "not run"
    rows = build_dashboard(ctx, status)
    fig, ax = plt.subplots(figsize=(10, 7.4)); ax.axis("off")
    ax.set_title("Week 3 data-quality scorecard (values from the executed pipeline)", fontsize=14, fontweight="bold")
    tab = ax.table(cellText=[[m, v if isinstance(v, str) else f"{int(v):,}"] for m, v in rows], colLabels=["Metric", "Value"], loc="center", cellLoc="left", colWidths=[0.55, 0.45])
    tab.auto_set_font_size(False); tab.set_fontsize(9.5); tab.scale(1, 1.55)
    for (r, c), cell in tab.get_celld().items():
        if r == 0: cell.set_facecolor("#1f6f8b"); cell.set_text_props(color="white", fontweight="bold")
        elif r == len(rows): cell.set_facecolor("#dff0e3" if counts.get("FAIL", 0) == 0 else "#f6d5d9")
        elif r % 2 == 0: cell.set_facecolor("#f1f5f8")
    _save(fig, "w3_fig10_quality_scorecard.png")


def build_assessment(ctx):
    """Comprehensive data-quality assessment table: one row per issue, every number taken from the executed pipeline."""
    S, df, N = ctx["stats"], ctx["df"], ctx["n_input"]
    D, O, ST, T, M = S["duplicates"], S["outliers"], S["standardization"], S["text"], S["missing"]
    mb = S["missing_before"]
    aud = pd.read_csv(config.TABLES_DIR / "w3_duplicate_audit_removed_rows.csv", dtype={"author_id": str, "product_id": str})
    pick = {
        "rec": df.loc[df.is_recommended.isna() & (df.review_year == 2012)].row_id.iloc[0], "notext": df.loc[~df.has_text].row_id.iloc[0],
        "ph": df.loc[df.reviewer_placeholder_flag].row_id.iloc[0], "grey": df.loc[df.eye_color == "Grey"].row_id.iloc[0],
        "brun": df.loc[df.hair_color == "brunette"].row_id.iloc[0], "nt": int(pd.read_csv(config.TABLES_DIR / "w3_t07_text_examples.csv").query("case == 'Negation contraction'").row_id.iloc[0]), "nov": df.loc[~df.has_votes].row_id.iloc[0],
        "cross": df.loc[df.crosspost_primary_flag].row_id.iloc[0], "rep": df.loc[df.repeat_author_product_flag].row_id.iloc[0],
        "star": df.loc[df.has_star_phrase].row_id.iloc[0], "free": df.loc[df.free_product_disclosure_flag].row_id.iloc[0],
        "nl": df.loc[df.non_latin_text_flag].row_id.iloc[0], "pname": df.loc[df.product_name != df.product_name_std].row_id.iloc[0],
        "unsure": df.loc[df.skin_tone_unsure_flag].row_id.iloc[0]}
    ex = pd.read_parquet(config.PROCESSED_DIR / "reviews_clean.parquet", columns=["row_id", "author_id", "product_id", "product_name", "rating", "submission_time", "total_feedback_count", "review_text", "eye_color", "hair_color", "skin_tone"],
                         filters=[("row_id", "in", [int(v) for v in pick.values()])]).set_index("row_id")
    def e(key, extra=""):
        r = ex.loc[int(pick[key])]
        return f"row_id {int(pick[key])}: author {r.author_id}, {r.product_id}, {r.submission_time}, {r.rating} star{'s' if r.rating != 1 else ''}" + (f"; {extra(r)}" if callable(extra) else (f"; {extra}" if extra else ""))
    snip = lambda r: "text: '" + str(r.review_text)[:70].replace("\n", " ") + "...'"
    pct = lambda x: round(100 * x / N, 3)
    V = json.load(open(config.RESULTS_DIR / "01_data_inspection.json"))["values"]
    brun_raw = int((df.hair_color == "brunette").sum() + (aud.hair_color == "brunette").sum())
    grey_raw = int((df.eye_color == "Grey").sum() + (aud.eye_color == "Grey").sum())
    unsure_raw = int(df.skin_tone_unsure_flag.sum() + (aud.skin_tone == "notSureST").sum())
    big = D["largest_group"]
    rows = [
        ("Missing recommendation label", "is_recommended", mb["is_recommended"], pct(mb["is_recommended"]), e("rec", "is_recommended blank"),
         f"Field was not collected before 2017 ({M['rec_missing_before_2017_pct']}% blank 2008-2016; {M['rec_missing_2018plus_pct']}% blank from 2018)", "Leave blank; add recommendation_recorded and recommendation_era; never impute",
         f"{int(df.is_recommended.isna().sum()):,} blanks remain ({int(aud.is_recommended.isna().sum())} were in removed duplicates); 0 values imputed", "V09, V10, V18c"),
        ("Missing review text", "review_text", mb["review_text"], pct(mb["review_text"]), e("notext", "no text"),
         "Rating-only review", "Keep row for rating/brand/product analysis; has_text excludes it from text tasks", f"{int((~df.has_text).sum()):,} rows without text retained and flagged", "V10, V15d"),
        ("Exact duplicate rows", "all 18 raw columns", D["exact_duplicate_extra_copies"], pct(D["exact_duplicate_extra_copies"]), f"largest group {big['group_size']} identical copies: author {big['author_id']}, {big['product_id']}, {big['review_date'][:10]}",
         f"{D['duplicate_groups']} groups, all inside one file; the same review submitted repeatedly", "Remove later copies, keep the first; write every removed row to an audit file", f"{D['rows_before']:,} -> {D['rows_after']:,} rows; {D['exact_duplicates_remaining']} duplicates remain", "V07, V08"),
        ("Placeholder reviewer IDs", "author_id", D["placeholder_rows_before"], pct(D["placeholder_rows_before"]), e("ph"),
         "Non-numeric IDs ('orderGen...', 'dummyUser') are system IDs, not people", "Flag reviewer_placeholder_flag; keep reviews; exclude from reviewer-level analysis", f"{D['placeholder_rows_after']} rows flagged, 0 removed", "V13"),
        ("Inconsistent colour label (Grey / gray)", "eye_color", grey_raw, pct(grey_raw), e("grey", "eye_color = Grey"),
         "Spelling variant of one word; the platform switched to 'gray' in 2023", "eye_color_std maps Grey -> gray; original kept", "eye_color_std has 0 'Grey'; original column unchanged", "V14"),
        ("Similar labels (brown / brunette)", "hair_color", brun_raw, pct(brun_raw), e("brun", "hair_color = brunette"),
         f"Different words; reviewers using them differ strongly (skin-tone distance {ST['brown_brunette']['tv_brown_vs_brunette_skin_tone']} vs noise {ST['brown_brunette']['tv_noise_floor_brown_halves_skin_tone']})", "Not merged; both kept in hair_color_std", "Decision recorded: KEEP SEPARATE", "V14"),
        ("Undefined helpfulness (zero votes)", "helpfulness", mb["helpfulness"], pct(mb["helpfulness"]), e("nov", "0 votes, helpfulness blank"),
         "A share of voters cannot exist without voters", "Leave blank; has_votes / helpfulness_defined separate 'zero votes' from 'unknown'", f"{int((~df.has_votes).sum()):,} undefined rows; blank exactly when votes = 0", "V11"),
        ("Several product IDs share one name", "product_id, product_name", ST["names_shared_by_multiple_ids_std"], None, f"{ST['names_shared_by_multiple_ids_std']} names, each shared by 2+ product IDs (size/set variants)", "Variants are separate catalogue entries", "Use product_id as key; product_name_std for display only", f"{df.product_id.nunique():,} IDs, each with one name, brand and price", "V06"),
        ("Unequal reviews per product", "product_id", V["products_lt10_reviews"], round(100 * V["products_lt10_reviews"] / V["n_products_reviewed"], 3), f"{V['products_lt10_reviews']} products < 10 reviews; maximum {V['reviews_per_product_max']:,}", "Popularity is very uneven", "product_review_count and product_min_n_flag (>= 508 reviews)", f"{S['features']['products_meeting_min_n']} products meet the 508-review rule", "V16"),
        ("Imbalanced rating distribution", "rating", int((df.rating <= 2).sum()), round(100 * (df.rating <= 2).mean(), 3), f"1-2 star reviews = {100 * (df.rating <= 2).mean():.1f}%; 5-star = {100 * (df.rating == 5).mean():.1f}%", "Customers rate favourably; negative reviews are rare", "rating_group feature; ratings untouched; modelling guidance in V18b", "Distribution unchanged by cleaning", "V18b"),
        ("Variant cross-posted reviews (new)", "author_id, product_id, review_text", D["crossposted_rows"], round(100 * D["crossposted_rows"] / ctx["n_output"], 3), e("cross"),
         f"One reviewer posts one text under 2+ product IDs of a brand ({D['crosspost_same_day_share_pct']}% same day)", "Flag crossposted_review_flag; mark primary copy; unique_review_flag for 'count once' analyses", f"{D['crosspost_non_primary_rows']:,} non-primary copies flagged, none removed", "V16"),
        ("Repeat author-product reviews", "author_id, product_id", D["repeat_flagged_before_dedup"], pct(D["repeat_flagged_before_dedup"]), e("rep"),
         f"Includes {D['repeat_flag_overlap_exact_duplicate']} exact duplicates and {D['repeat_flag_overlap_placeholder']} placeholder rows", "Flag only; counted before and after deduplication", f"{D['repeat_flagged_after_dedup']:,} flagged after removing duplicates", "V13"),
        ("Repeated spaces in product names", "product_name", ST["product_name_rows_changed"], pct(ST["product_name_rows_changed"]), e("pname", lambda r: f"name '{r.product_name}'"),
         "Source formatting", "product_name_std collapses spaces; product_id remains key", f"No two names collide after cleaning ({ST['product_names_distinct_raw']:,} distinct before, {ST['product_names_distinct_std']:,} after)", "V06"),
        ("Star-rating phrases inside review text", "review_text", T["raw_rows_with_star_phrases"], pct(T["raw_rows_with_star_phrases"]), e("star", snip),
         "Reviewer restates the label ('2 stars', '4/5')", "Removed from review_text_norm; has_star_phrase flag keeps the fact", "0 star phrases remain in normalised text", "V15a, V18e"),
        ("Text noise: curly quotes, contractions, repeated spaces, HTML, URLs", "review_text", T["raw_rows_with_curly_quotes"], pct(T["raw_rows_with_curly_quotes"]), e("nt", snip),
         f"{T['raw_rows_with_n_t_contractions']:,} reviews use n't contractions; {T['raw_rows_with_html_tags']} HTML tags; {T['raw_rows_with_urls']} URLs", "Normalise into review_text_norm; original text preserved", "0 HTML/URL/upper case remain; negations kept", "V15a-V15d"),
        ("Reviews without Latin letters", "review_text", O["non_latin_text_rows"], pct(O["non_latin_text_rows"]), e("nl", snip), "Written in Chinese or Russian script", "non_latin_text_flag; kept; excluded from English text modelling", "Flagged, 0 removed", "V15d"),
        ("Free / complimentary product disclosures", "review_text", T["raw_rows_with_free_product_disclosure"], pct(T["raw_rows_with_free_product_disclosure"]), e("free", snip),
         "Reviewer says the product was free or a sample, which can bias opinions", "free_product_disclosure_flag (keyword rule)", "Flagged; precision only spot-checked", "V22"),
        ("Extreme values (length, votes, price)", "word_count, total_feedback_count, price_usd", O["rows_flagged_any_outlier"], round(100 * O["rows_flagged_any_outlier"] / ctx["n_output"], 3), f"longest review {int(df.word_count.max()):,} words; up to {O['votes_max']:,} votes; highest price ${O['price_max']:,.0f}",
         "Investigation shows genuine long reviews, viral reviews and a luxury product", "Flag; keep; capped/log copies for modelling", "0 records removed", "V12, V21"),
        ("'notSureST' skin-tone answer", "skin_tone", unsure_raw, pct(unsure_raw), e("unsure"), "A non-answer stored as a tone", "skin_tone_std = missing; flag skin_tone_unsure_flag", "Original kept", "V14"),
    ]
    out = pd.DataFrame(rows, columns=["issue", "columns", "affected_records", "pct_of_records", "example_records", "reason", "cleaning_strategy", "actual_result", "validation"])
    cleaned_base = ["Variant cross-posted reviews (new)", "Repeated spaces in product names", "Star-rating phrases inside review text", "Reviews without Latin letters",
                    "Free / complimentary product disclosures", "Extreme values (length, votes, price)", "Text noise: curly quotes, contractions, repeated spaces, HTML, URLs"]
    out["pct_of_records"] = out["pct_of_records"].astype(object)
    out["base"] = np.where(out.issue.isin(cleaned_base), f"{ctx['n_output']:,} cleaned reviews", f"{N:,} raw reviews")
    out.loc[out.issue == "Unequal reviews per product", "base"] = f"{V['n_products_reviewed']:,} products"
    out.loc[out.issue == "Several product IDs share one name", ["base", "pct_of_records"]] = ["product names", "n/a"]
    m = out.issue.isin(cleaned_base)
    out.loc[m, "pct_of_records"] = (100 * out.loc[m, "affected_records"] / ctx["n_output"]).round(3)
    out.loc[out.issue == "Repeat author-product reviews", "base"] = f"{N:,} raw reviews (before deduplication)"
    out.to_csv(config.TABLES_DIR / "w3_t16_data_quality_assessment.csv", index=False)


def run(ctx):
    for f in (fig_missing, fig_duplicates, fig_ratings, fig_outliers, fig_standardization, fig_text_length, fig_recommendation_era, fig_crosspost, fig_flowchart):
        f(ctx)
        ctx["log"].info("figure created by %s", f.__name__)
    build_dashboard(ctx)
    build_assessment(ctx)


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(11)
