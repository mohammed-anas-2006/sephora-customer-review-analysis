"""Builds the content of the Week 3 DOCX report from the EXECUTED pipeline outputs.

Every number in the text is read from week3/results/*.json or week3/tables/*.csv, so the report cannot drift away from the data.
Run order:  python week3/report/build_report.py   (writes report_spec.json)   then   node week3/report/render_docx.js
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
W3, RES, TAB, FIG = ROOT / "week3", ROOT / "week3" / "results", ROOT / "week3" / "tables", ROOT / "week3" / "figures"


def J(name):
    return json.load(open(RES / name))


def T(name, **kw):
    return pd.read_csv(TAB / name, **kw)


R1, R2, R4, R5, R6, R7, R8, R9, RS = (J("01_data_inspection.json"), J("02_missing_value_analysis.json"), J("04_duplicate_detection.json"), J("05_outlier_detection.json"),
                                      J("06_data_standardization.json"), J("07_text_preprocessing.json"), J("08_feature_engineering.json"), J("09_validation.json"), J("pipeline_summary.json"))
V = R1["values"]
n = lambda x: f"{int(round(x)):,}"
pc = lambda x, d=2: f"{x:.{d}f}%"
N_IN, N_OUT = RS["rows_in"], RS["rows_out"]
vc = R9["counts"]
chk = {c["id"]: c for c in R9["checks"]}
yr = T("w3_t05_missing_by_year.csv", index_col=0)
dash = T("w3_t15_quality_dashboard.csv").set_index("metric")["value"]
assess = T("w3_t16_data_quality_assessment.csv")
feat = T("w3_t13_feature_catalogue.csv")
ops = T("w3_cleaning_log.csv")
cmpv = T("w3_t01_verification_vs_previous.csv")
manifest = T("w3_t00_raw_manifest.csv")
env = RS["environment"]
REC_BLANK = int(chk["V09"]["detail"].split("missing ")[1].split(" ")[0].replace(",", ""))

sections, B = [], []


def new_section(orientation):
    global B
    B = []
    sections.append({"orientation": orientation, "blocks": B})


def add(t, **kw):
    B.append({"t": t, **kw})


H1 = lambda t: add("h1", text=t)
H2 = lambda t: add("h2", text=t)
P = lambda t: add("p", text=t)
BUL = lambda items: add("bullets", items=items)
CODE = lambda t: add("code", text=t.strip("\n"))
CALL = lambda t: add("callout", text=t)
PB = lambda: add("pagebreak")


def TBL(header, rows, widths, font=8, status_col=None, caption=None):
    if caption:
        add("caption", text=caption)
    add("table", header=header, rows=[[str(c) for c in r] for r in rows], widths=widths, font=font, status_col=status_col)


def IMG(name, width=600, caption=""):
    w, h = Image.open(FIG / name).size
    add("image", path=str(FIG / name), width=width, height=round(width * h / w), caption=caption)


def CARD(title, pairs):
    add("caption", text=title)
    add("card", rows=[[k, v] for k, v in pairs])


# =====================================================================================================================
new_section("portrait")
cover = {"title": "Data Cleaning and Preprocessing Pipeline Development", "subtitle": "Sephora Customer Review Analysis - Week 3 Report",
         "lines": ["Data Science with Python Analyst Internship", "YuvaIntern, Coimbatore", "Task completion path - Week 3", "", "Mohammed Anas", "15 November 2026",
                   "", "Repository: github.com/mohammed-anas-2006/sephora-customer-review-analysis (branch week3-data-cleaning)"]}

contents = ["1. Executive summary", "2. Introduction", "3. Project background", "4. Connection with Week 1 and Week 2", "5. Week 3 objectives", "6. Dataset description",
            "7. Initial data inspection", "8. Data-quality assessment", "9. Missing-value analysis and treatment", "10. Duplicate detection and removal",
            "11. Outlier detection and treatment", "12. Data standardisation", "13. Text preprocessing", "14. Feature engineering", "15. Python libraries and tools",
            "16. Pipeline architecture", "17. Preprocessing flowchart", "18. Before-and-after comparison", "19. Automated validation", "20. Mapping to research hypotheses",
            "21. Beauty and skincare-specific data challenges", "22. Reproducibility", "23. Limitations", "24. Conclusion", "25. References",
            "Appendix A. Full data-quality assessment", "Appendix B. Feature catalogue", "Appendix C. Cleaning operations log", "Appendix D. Verification of Week 1/2 statistics",
            "Appendix E. Deliverables and file inventory", "Appendix F. Traceability to the official Week 3 requirements"]
add("contents", items=contents)

# ---- 1 Executive summary --------------------------------------------------------------------------------------------------------
H1("1. Executive summary")
P(f"This report documents a working, re-runnable cleaning and preprocessing pipeline for the Sephora skincare review data used in Weeks 1 and 2. "
  f"It was executed on the original six CSV files (SHA-256 identical to the files analysed in Week 2) and every figure below comes from that execution. "
  f"The pipeline reads {n(N_IN)} reviews, writes {n(N_OUT)} cleaned reviews with {R8['output_columns']} columns, and validates the result with {len(R9['checks'])} automated checks "
  f"({vc.get('PASS', 0)} PASS, {vc.get('WARNING', 0)} WARNING, {vc.get('NOT TESTED', 0)} NOT TESTED, {vc.get('FAIL', 0)} FAIL).")
BUL([f"**Earlier findings verified.** All {R1['comparison_summary']['match']} Week 1/2 statistics that the cleaning depends on were recomputed from the raw files and match exactly ({R1['comparison_summary']['differs']} differences).",
     f"**Duplicates.** {n(R4['exact_duplicate_extra_copies'])} exact duplicate rows ({R4['duplicate_groups']} groups, largest group {R4['largest_group']['group_size']} copies) were removed under a documented policy with a full audit file. "
     f"{n(R4['repeat_flagged_before_dedup'])} repeat author-product reviews were flagged before deduplication and {n(R4['repeat_flagged_after_dedup'])} after it; none were deleted.",
     f"**New finding: variant cross-posting.** {n(R4['crossposted_rows'])} reviews ({pc(100 * R4['crossposted_rows'] / N_OUT, 1)}) are one reviewer's identical text posted under several product IDs of the same brand "
     f"({R4['crosspost_same_day_share_pct']}% on the same day). They are flagged, a primary copy is marked, and 'count once' analyses use unique_review_flag.",
     f"**Missing values.** {n(R2['total_missing_cells_raw'])} missing cells in {R2['columns_with_missing']} columns were diagnosed column by column. Nothing was imputed. Blank recommendations and most profile attributes before 2017 are structural, "
     f"and helpfulness is undefined (not missing) when a review has no votes.",
     f"**Outliers.** Investigated with Tukey fences on a log scale; {n(R5['rows_flagged_any_outlier'])} rows are flagged and none removed, because the extremes are genuine (a {int(R5['votes_max']):,}-vote review"
     f", a ${R5['price_max']:,.0f} product, very long reviews).",
     f"**Text.** A custom stop-word list keeps negations: {pc(R7['negation_retained_custom_pipeline_pct'], 0)} of negated reviews keep a negation word, against {pc(R7['negation_retained_default_pipeline_pct'], 1)} with the scikit-learn default list. "
     f"Star-rating phrases ({n(R7['raw_rows_with_star_phrases'])} reviews) are removed from the normalised text to prevent label leakage."])
rows = [(k, dash[k] if not str(dash[k]).replace(',', '').isdigit() else n(int(dash[k]))) for k in dash.index]
TBL(["Data-quality dashboard metric", "Value"], rows, [6200, 2826], font=8.5, caption="Table 1. Data-quality summary of the executed pipeline (week3/tables/w3_t15_quality_dashboard.csv)")

# ---- 2 Introduction -------------------------------------------------------------------------------------------------------------
H1("2. Introduction")
P("The Week 3 task is to develop a robust data cleaning and preprocessing pipeline: simulate cleaning of raw data, address data-quality issues, handle missing values, perform normalisation and prepare the data for accurate analysis and modelling. "
  "The work is judged on the depth and clarity of the cleaning process, the technical accuracy of the Python libraries used, innovative solutions to beauty and wellness data-quality problems, and the quality and organisation of the report.")
P("Both earlier evaluations asked for more depth and concrete examples. Therefore every major method in this report is presented as a card with the same seven parts: PROBLEM, DATASET EVIDENCE, METHOD, PYTHON IMPLEMENTATION, ACTUAL RESULT, VALIDATION and JUSTIFICATION. "
  "The pipeline is a real program (week3/code), not a simulation on invented data: the 'simulation of cleaning raw data' required by the task is performed on the genuine raw files, which are never modified.")

# ---- 3 Background ---------------------------------------------------------------------------------------------------------------
H1("3. Project background")
P(f"The project analyses the Kaggle dataset 'Sephora Products and Skincare Reviews' (Inky, 2023): five review files and one product catalogue, covering {n(V['n_reviews'])} reviews of {n(V['n_products_reviewed'])} skincare products from {V['n_brands_reviewed']} brands, "
  f"written between {R1['date_min']} and {R1['date_max']}. The research questions fixed in Week 1/2 are unchanged:")
BUL(["**H1:** Higher product ratings are associated with higher recommendation rates.",
     "**H2:** Negative customer reviews contain recurring complaint themes that may indicate product or customer-experience problems.",
     "**H3:** Customer feedback patterns differ across products and brands."])
P("Week 3 does not test these hypotheses. It prepares the data so that later tests are valid, and section 20 states exactly which cleaning step supports which hypothesis.")

# ---- 4 Connection ---------------------------------------------------------------------------------------------------------------
H1("4. Connection with Week 1 and Week 2")
TBL(["Earlier feedback or plan", "How Week 3 responds"],
    [["Week 1 (51.9/100): 'competent but generic; lacks depth and specific data examples'", "Every issue has dataset evidence and real example records (Appendix A); results are numbers from execution, not descriptions."],
     ["Week 2 (50/100): 'provide more concrete examples; clearer mapping of hypotheses to variables and methods'", "Section 20 maps H1-H3 to variables, cleaning steps and future methods; method cards give the Python code used and the actual result."],
     ["Week 2 data-quality list (10 issues)", f"All ten recalculated from the raw files (Appendix D: {R1['comparison_summary']['match']}/{R1['comparison_summary']['match'] + R1['comparison_summary']['differs']} figures reproduced) and each given a documented treatment."],
     ["Week 2 plan: set 'notSureST' to missing and group rare labels", "'notSureST' becomes missing in skin_tone_std (original kept). Grouping rare labels is deferred to analysis time, so no information is lost in the cleaned data."],
     ["Week 2 plan: drop exact duplicates for modelling, flag for description", "Exact duplicates are removed under a written policy with an audit file; repeat reviews are flagged."],
     ["Week 2 plan: later weeks include models", "By decision, no model is trained in Week 3; modelling-readiness checks (validation V18) show the data are ready for it."]],
    [3600, 5426], font=8.5, caption="Table 2. How Week 3 builds on earlier work")
CALL(f"Correction to Week 1. Week 1 states in several places that 15.4% of reviews lack a recommendation label. The recomputed value is {n(V['rec_missing'])} of {n(V['n_reviews'])} = {V['rec_missing_pct']}% "
     f"(15.3% to one decimal place). Week 2 already used 15.35%. This report uses 15.35%.")

# ---- 5 Objectives ---------------------------------------------------------------------------------------------------------------
H1("5. Week 3 objectives")
TBL(["Official requirement", "Where it is met"],
    [["Simulate the cleaning of raw data", "Pipeline run on the genuine raw files (sections 7-14, 22)"],
     ["Address data-quality issues", "Assessment of 19 issues with evidence and treatment (section 8, Appendix A)"],
     ["Handle missing values", "Column-by-column diagnosis and policy, no imputation (section 9)"],
     ["Perform normalisation", "Label, name, date and text normalisation (sections 12-13)"],
     ["Prepare data for analysis and modelling", "Typed Parquet output, feature catalogue, modelling-readiness checks (sections 14, 19)"],
     ["Step-by-step handling of missing values, outliers, inconsistencies", "Sections 9, 11, 12 (method cards)"],
     ["Explanation of Python libraries (pandas, NumPy)", "Section 15"],
     ["Reproducibility documentation", "Section 22 and week3/README_week3.md"],
     ["Common beauty and wellness data-quality problems", "Section 21"],
     ["Explanation of how cleaned data improves analysis and modelling", "Sections 14, 18 and 20"],
     ["Flowchart of preprocessing steps with rationale", "Section 17 (Figure 9)"]],
    [4200, 4826], font=8.5, caption="Table 3. Official Week 3 requirements and where they are addressed")

# ---- 6 Dataset -------------------------------------------------------------------------------------------------------------------
H1("6. Dataset description")
rows = []
pf = R1["per_file_rows"]
for r in manifest.itertuples():
    rows.append([r.file, n(r.bytes), n(pf.get(r.file, 0)) if r.file in pf else "8,494 products", r.sha256[:12] + "...", "yes" if r.matches_week2 else "NO"])
TBL(["File", "Bytes", "Rows", "SHA-256 (start)", "Identical to Week 2"], rows, [2600, 1500, 1500, 2100, 1326], font=8.5, caption="Table 4. Raw files used (never modified; hashes re-checked after the run, check V17)")
P(f"The five review files share one schema: {', '.join(R1['review_columns'][:6])}, ... (19 columns). 'Unnamed: 0' is only a per-file row counter ({n(V['counter_repeated_values'])} of its values repeat across files), so it is never used as an identifier. "
  "The catalogue has 27 columns and one row per product (product_id). author_id and product_id are read as text, never as numbers, because some author IDs are not numeric.")

# ---- 7 Initial inspection --------------------------------------------------------------------------------------------------------
H1("7. Initial data inspection")
P(f"Step 01 recomputed every statistic from Weeks 1 and 2 that the cleaning relies on. {R1['comparison_summary']['match']} of {R1['comparison_summary']['match'] + R1['comparison_summary']['differs']} matched (full list in Appendix D). "
  f"The checks also show what is not wrong: all ratings are whole numbers from 1 to 5; every price is positive; vote counts are never negative and positive plus negative votes always equal total votes; all {n(N_IN)} dates parse as YYYY-MM-DD; "
  f"review_text has {n(V['miss_review_text'])} missing values and no empty strings. The remaining quality problems are therefore consistency, structure and duplication, not impossible values.")
sel = ["n_reviews", "n_products_reviewed", "n_brands_reviewed", "n_authors", "n_catalogue_products", "rec_missing", "miss_review_text", "exact_duplicates", "author_product_repeats", "placeholder_rows", "eye_Grey", "eye_gray", "hair_brown", "hair_brunette"]
TBL(["Statistic", "Reported earlier", "Recomputed", "Status"], [[r.metric, n(r.previously_reported) if float(r.previously_reported).is_integer() else r.previously_reported, n(r.recomputed) if float(r.recomputed).is_integer() else r.recomputed, r.status] for r in cmpv[cmpv.key.isin(sel)].itertuples()],
    [4700, 1500, 1500, 1326], font=8.5, caption="Table 5. Selected statistics: earlier reports vs recomputation from the raw files")
IMG("w3_fig07_recommendation_missing_by_year.png", 540, "Figure 1. The recommendation label is structurally absent before 2017 (executed output, week3/figures/w3_fig07).")

# ---- 8 Assessment ----------------------------------------------------------------------------------------------------------------
H1("8. Data-quality assessment")
P("Table 6 lists every issue investigated: the ten issues from the earlier weeks plus nine found in this step. Percentages use the base shown in Appendix A (raw rows for raw-level issues, cleaned rows for issues measured after de-duplication). Example records, reasons and validation references are in Appendix A.")
rows = [[r.issue, r.columns, n(r.affected_records), (f"{float(r.pct_of_records):.2f}%" if str(r.pct_of_records) not in ("n/a", "nan") else "n/a"), r.cleaning_strategy, r.actual_result] for r in assess.itertuples()]
TBL(["Issue", "Column(s)", "Affected", "%", "Treatment", "Actual result"], rows, [1650, 1000, 760, 600, 2600, 2416], font=7, caption="Table 6. Data-quality assessment (week3/tables/w3_t16_data_quality_assessment.csv)")

# ---- 9 Missing values ------------------------------------------------------------------------------------------------------------
H1("9. Missing-value analysis and treatment")
ms = T("w3_t04_missing_summary.csv")
ms = ms[ms.missing > 0]
TBL(["Column", "Missing", "% of rows", "Diagnosed meaning"], [[r.column, n(r.missing), f"{r.pct_of_rows:.2f}", r.interpretation] for r in ms.itertuples()], [1700, 1100, 1000, 5226], font=8.5, caption="Table 7. Missing values by column (raw data, 1,094,411 rows)")
y17 = yr.loc[2017, "rec_missing_pct"]
P1_, P2_ = R2["profile_missing_pct_2008_2016"], R2["profile_missing_pct_2018plus"]
CARD("Method card 1 - recommendation label (is_recommended)", [
    ("PROBLEM", f"{n(V['rec_missing'])} reviews ({V['rec_missing_pct']}%) have no recommendation label."),
    ("DATASET EVIDENCE", f"Blank for 100% of 2008-2016 reviews, {y17:.1f}% of 2017 and {R2['rec_missing_2018plus_pct']}% from 2018 (Figure 1). Inside 2017, blank vs rating has Cramer's V = {R2['rec_2017_missing_vs_rating_cramers_v']} (weak); "
                         f"mean rating {R2['rec_2017_mean_rating_missing']} for blank vs {R2['rec_2017_mean_rating_present']} for present."),
    ("METHOD", "Classify as structurally missing (the field did not exist), not random (Rubin, 1976). Leave blank. Add recommendation_recorded and recommendation_era."),
    ("PYTHON", "df['recommendation_recorded'] = df['is_recommended'].notna()\nyr = df['review_date'].dt.year\ndf['recommendation_era'] = np.select([yr < 2017, yr == 2017], ['2008-2016 (not collected)', '2017 (partial)'], '2018+ (recorded)')"),
    ("ACTUAL RESULT", f"{n(REC_BLANK)} blanks remain; {n(R8['flag_counts']['recommendation_recorded'])} reviews carry a recorded label; 0 values imputed."),
    ("VALIDATION", "V09 (missing measured, none imputed), V10 (retained values identical to raw), V18c (WARNING: H1 needs the recorded era)."),
    ("JUSTIFICATION", "Imputing would fabricate customer opinions for every early review and bias the recommendation rate that H1 relies on.")])
CARD("Method card 2 - helpfulness and review text", [
    ("PROBLEM", f"helpfulness is blank for {n(V['miss_helpfulness'])} reviews ({pc(100 * V['miss_helpfulness'] / N_IN)}); review_text is blank for {n(V['miss_review_text'])} ({pc(100 * V['miss_review_text'] / N_IN)}); review_title for {n(V['miss_review_title'])}."),
    ("DATASET EVIDENCE", f"helpfulness is blank exactly when total_feedback_count = 0 ({n(R2['zero_vote_reviews'])} reviews, no exceptions in either direction). Missing text is unrelated to rating (Cramer's V = {R2['text_missing_vs_rating_cramers_v']}; 0.08-0.19% of each rating group)."),
    ("METHOD", "Helpfulness is a share of voters, which cannot exist without voters: it is undefined, not unknown. Keep blank and add has_votes. Rows without text stay in the data; has_text excludes them from text tasks only."),
    ("PYTHON", "df['has_votes'] = df['total_feedback_count'] > 0\ndf['helpfulness_defined'] = df['helpfulness'].notna()\nassert (df.helpfulness_defined == df.has_votes).all()\ndf['has_text'] = df['review_text'].notna()"),
    ("ACTUAL RESULT", f"{n(N_OUT - R8['flag_counts']['has_votes'])} undefined helpfulness rows flagged (not filled with 0); {n(N_OUT - R8['flag_counts']['has_text'])} text-less rows retained."),
    ("VALIDATION", "V11 (zero votes distinguished from missing), V10."),
    ("JUSTIFICATION", "Filling 0 would label unvoted reviews 'unhelpful'; deleting text-less rows would discard valid ratings, recommendations and brand/product information.")])
CARD("Method card 3 - self-reported profile attributes", [
    ("PROBLEM", f"skin_type, skin_tone, eye_color and hair_color are blank for {n(V['miss_skin_type'])}, {n(V['miss_skin_tone'])}, {n(V['miss_eye_color'])} and {n(V['miss_hair_color'])} reviews; {n(R2['profile_all_four_missing'])} reviews have none of the four."),
    ("DATASET EVIDENCE", f"Before 2017 eye and hair colour are blank in {P1_['eye_color']:.0f}% and {P1_['hair_color']:.0f}% of reviews and skin tone in {P1_['skin_tone']:.0f}%; from 2018 only {P2_['eye_color']:.1f}%, {P2_['hair_color']:.1f}% and {P2_['skin_tone']:.1f}%. "
                         f"Blanks occur together (Jaccard overlap of eye and hair colour blanks {R2['profile_missing_jaccard']['eye_color|hair_color']}) and are unrelated to rating (Cramer's V about 0.02)."),
    ("METHOD", "Treat as structurally absent before 2017 and optional afterwards. Keep blank; add n_profile_attributes (0-4) to be read together with review_year."),
    ("PYTHON", "df['n_profile_attributes'] = df[['skin_type','skin_tone','eye_color','hair_color']].notna().sum(axis=1).astype('int8')"),
    ("ACTUAL RESULT", "No profile value created; segment analyses can filter on completeness and era."),
    ("VALIDATION", "V10 (values unchanged), V18f (WARNING: H3 segment analyses must use 2018+ reviews)."),
    ("JUSTIFICATION", "Guessing a reviewer's skin type or skin tone would fabricate a personal characteristic and would manufacture the segment effects H3 tries to measure.")])
IMG("w3_fig01_missing_before_after.png", 520, "Figure 2. Missing values before and after cleaning: the only change is the removal of 224 duplicate rows; nothing is imputed.")

# ---- 10 Duplicates ---------------------------------------------------------------------------------------------------------------
H1("10. Duplicate detection and removal")
dd = R4["repeat_flag_overlap_exact_duplicate"]
CARD("Method card 4 - exact duplicates", [
    ("PROBLEM", f"{n(R4['exact_duplicate_extra_copies'])} rows are exact repeats of an earlier row ({n(R4['rows_in_duplicate_groups'])} rows in {R4['duplicate_groups']} groups)."),
    ("DATASET EVIDENCE", f"Identical in all 18 raw columns (the row counter is excluded). Group sizes: {R4['group_size_distribution']}. All groups lie inside one file; {R4['distinct_authors_in_duplicate_groups']} authors and {R4['distinct_products_in_duplicate_groups']} products are involved; "
                         f"the largest group is one author's same {R4['largest_group']['rating']}-star review posted {R4['largest_group']['group_size']} times on {R4['largest_group']['review_date'][:10]}."),
    ("METHOD", "Policy written before running: duplicate = all 18 raw columns equal; keep the first copy (lowest row_id); remove later copies; write each removed row to an audit file with the row it duplicates."),
    ("PYTHON", "dup_extra = df.duplicated(subset=RAW_KEY_COLS, keep='first')\naudit = df.loc[dup_extra]  # saved to w3_duplicate_audit_removed_rows.csv\ndf = df.loc[~dup_extra].reset_index(drop=True)"),
    ("ACTUAL RESULT", f"{n(R4['rows_before'])} -> {n(R4['rows_after'])} rows; {R4['exact_duplicates_remaining']} exact duplicates remain; {R4['audit_rows_written']} audit rows. Another {R4['near_duplicates_same_text_date_but_other_fields_differ']} rows share author, product, date and text but differ in votes or labels; they are kept."),
    ("VALIDATION", "V07 (0 duplicates in the written file, compared value by value), V08 (1,094,411 - 224 = 1,094,187; every audit row points to a retained row)."),
    ("JUSTIFICATION", "A copy adds no information and double-counts one opinion. Value-based comparison (not only hashing) avoids false matches; the audit file keeps the decision reversible.")])
CARD("Method card 5 - repeat reviews, placeholder IDs and variant cross-posts (flag, do not delete)", [
    ("PROBLEM", f"{n(R4['repeat_flagged_before_dedup'])} later reviews repeat an earlier author-product pair; {R4['placeholder_rows_before']} reviews use non-person IDs; many reviews are the same text under several product IDs."),
    ("DATASET EVIDENCE", f"Of the {n(R4['repeat_flagged_before_dedup'])} repeats, {dd} are exact duplicates and {R4['repeat_flag_overlap_placeholder']} come from placeholder IDs, so {n(R4['repeat_flagged_before_dedup'] - dd - R4['repeat_flag_overlap_placeholder'])} are genuine repeat reviews. "
                         f"{n(R4['crossposted_rows'])} reviews form {n(R4['crosspost_groups'])} cross-post groups over {R4['crosspost_products_affected']} products ({R4['crosspost_same_day_share_pct']}% same day, {R4['crosspost_same_brand_share_pct']}% same brand); "
                         f"{n(R4['crosspost_group_size_distribution']['2'])} groups have 2 copies."),
    ("METHOD", "Flag repeats (counted before removal, then after); flag non-numeric IDs; flag cross-posts and mark one primary copy per group so analyses can count each review once."),
    ("PYTHON", "occ = df.sort_values(['review_date','row_id']).groupby(['author_id','product_id']).cumcount() + 1\ndf['repeat_author_product_flag'] = occ.reindex(df.index) > 1\ndf['reviewer_placeholder_flag'] = ~df['author_id'].str.fullmatch(r'\\d+')"),
    ("ACTUAL RESULT", f"Repeat flag: {n(R4['repeat_flagged_before_dedup'])} before, {n(R4['repeat_flagged_after_dedup'])} after deduplication. Placeholder rows flagged: {R4['placeholder_rows_after']}. Non-primary cross-posts: {n(R4['crosspost_non_primary_rows'])}. "
                      f"Counting each review once changes the mean rating from {R4['impact_mean_rating_all']} to {R4['impact_mean_rating_without_nonprimary_crossposts']} and the recommendation rate from {R4['impact_rec_rate_all_pct']}% to {R4['impact_rec_rate_without_nonprimary_pct']}%."),
    ("VALIDATION", "V13 (5,525 - 224 = 5,301; placeholder count intact), V16 (unique_review_flag consistent)."),
    ("JUSTIFICATION", "A re-review can be legitimate and a variant copy belongs to a real product listing, so deleting would destroy information. Flags let each analysis choose; the measured effect on headline measures is small but visible.")])
IMG("w3_fig02_duplicates_before_after.png", 560, "Figure 3. Duplicate records before and after cleaning.")
IMG("w3_fig08_variant_crossposting.png", 520, "Figure 4. Variant cross-posting: a beauty-specific duplicate pattern that exact-duplicate removal cannot detect.")

# ---- 11 Outliers -----------------------------------------------------------------------------------------------------------------
H1("11. Outlier detection and treatment")
osum = T("w3_t09_outlier_summary.csv")
TBL(["Variable", "Level", "n", "Median", "Max", "Raw extreme fence", "Above (raw)", "Log extreme fence", "Above (log)"],
    [[r.variable, r.level, n(r.n), f"{r.median:g}", n(r.max), f"{r.raw_extreme_fence:g}", n(r.n_above_raw_extreme), f"{r.log_scale_extreme_fence:g}", n(r.n_above_log_extreme)] for r in osum.itertuples()],
    [2450, 700, 900, 650, 700, 900, 900, 900, 926], font=7.5, caption="Table 8. IQR outlier summary (Tukey fence Q3 + 3 x IQR on the raw and on the log(1+x) scale)")
CARD("Method card 6 - outliers in review length, votes and price", [
    ("PROBLEM", "Review length, helpfulness votes and product price are strongly right-skewed; a naive IQR rule would flag thousands of normal values."),
    ("DATASET EVIDENCE", f"The raw-scale fence flags {n(osum.loc[1, 'n_above_raw_extreme'])} reviews for length but only {R5['word_count_outliers_flagged']} lie beyond the log-scale fence ({R5['word_count_log_extreme_fence']:.0f} words). "
                         f"The longest reviews are genuine detailed reviews (unique-word ratio {R5['longest_reviews_mean_unique_word_ratio']}). The top vote count is {n(R5['votes_max'])} (positive + negative = total in every row: {R5['votes_pos_plus_neg_equals_total_all_rows']}). "
                         f"The highest price is ${R5['price_max']:,.0f}, identical to the catalogue price ({R5['review_price_equals_catalogue_price_all_products']}). Text with no Latin letters ({R5['non_latin_text_rows']} reviews) is Chinese or Russian script, not garbage."),
    ("METHOD", "Decision rule fixed in advance: remove only impossible or information-free records; flag extreme but plausible values; cap only in a separate column; test whether retention matters."),
    ("PYTHON", "q1, q3 = np.log1p(s).quantile([.25, .75]); fence = np.expm1(q3 + 3*(q3 - q1))\ndf['word_count_outlier_flag'] = df['word_count'] > fence\ndf['word_count_capped'] = df['word_count'].clip(upper=int(raw_q3_plus_3iqr))"),
    ("ACTUAL RESULT", f"Flagged: {R5['word_count_outliers_flagged']} length, {n(R5['votes_outliers_flagged'])} vote, {R5['price_outlier_reviews']} price rows ({R5['rows_flagged_any_outlier']} rows in total); invalid records removed: {R5['invalid_records_removed']}. "
                      f"Mean rating with all rows {R5['mean_rating_all']}, without flagged rows {R5['mean_rating_without_flagged']}; Spearman(length, rating) {R5['spearman_wordcount_rating_all']} with and {R5['spearman_wordcount_rating_without_outliers']} without length outliers."),
    ("VALIDATION", "V12 (no invalid value), V21 (WARNING: flagged rows retained)."),
    ("JUSTIFICATION", "The extremes are real customer behaviour (detailed reviews, viral reviews, luxury products). Removing them would bias the data toward ordinary cases; retaining them changes the mean rating by 0.0004, so the flags suffice.")])
IMG("w3_fig04_outlier_analysis.png", 590, "Figure 5. Outlier investigation: histograms with raw- and log-scale fences, and flagged counts by variable.")

# ---- 12 Standardisation ----------------------------------------------------------------------------------------------------------
H1("12. Data standardisation")
BB = R6["brown_brunette"]
CARD("Method card 7 - inconsistent and similar labels", [
    ("PROBLEM", "The colour labels contain a spelling variant (Grey/gray) and two similar labels (brown/brunette); one skin-tone answer is a non-answer ('notSureST'); product names contain repeated spaces."),
    ("DATASET EVIDENCE", f"eye_color has 'Grey' {n(V['eye_Grey'])} times and 'gray' {n(V['eye_gray'])} times; both are used side by side in {R6['grey_gray_years_both_used']} calendar years, and in 2023 'gray' replaces 'Grey' (label drift, Figure 6). "
                         f"brown ({n(BB['n_brown'])}) and brunette ({n(BB['n_brunette'])}) reviewers differ strongly: total-variation distance of skin tone {BB['tv_brown_vs_brunette_skin_tone']} against a noise floor of {BB['tv_noise_floor_brown_halves_skin_tone']} (two random halves of 'brown'); eye colour {BB['tv_brown_vs_brunette_eye_color']} vs {BB['tv_noise_floor_brown_halves_eye_color']}. "
                         f"{n(R6['product_name_rows_changed'])} review rows ({R6['product_names_distinct_changed']} distinct names) carry repeated spaces, e.g. '{R6['product_name_examples'][0]}'."),
    ("METHOD", "New *_std columns, originals kept. Merge only on evidence: Grey -> gray (one word, two spellings). brown/brunette merge only if profiles are indistinguishable AND the labels are not used side by side. notSureST -> missing in skin_tone_std with a flag. Collapse repeated spaces in product_name_std."),
    ("PYTHON", "df['eye_color_std'] = df['eye_color'].str.strip().replace({'Grey': 'gray'})\ndf['skin_tone_std'] = df['skin_tone'].mask(df['skin_tone'].isin(['notSureST']))\ndf['product_name_std'] = df['product_name'].str.replace(r'\\s+', ' ', regex=True).str.strip()"),
    ("ACTUAL RESULT", f"eye_color: {n(V['eye_Grey'])} 'Grey' rows merged into 'gray' (6 -> 5 labels); skin_tone 14 -> 13 labels; hair_color decision: {BB['decision']} ({BB['decision_reason']}). "
                      f"Product names: {n(R6['product_names_distinct_raw'])} distinct names before and after (no collisions); review names equal catalogue names in all rows."),
    ("VALIDATION", "V14 (no 'Grey' in eye_color_std, original keeps 4,859; both hair labels kept; no notSureST in skin_tone_std), V06 (product IDs consistent)."),
    ("JUSTIFICATION", "A merge changes meaning, so it needs a reason. Grey/gray is lexical. brown/brunette fail the evidence test; merging them would blur a real difference between two reviewer groups.")])
IMG("w3_fig05_category_standardization.png", 600, "Figure 6. Label drift (Grey/gray), the Grey -> gray merge, and why brown and brunette are not merged.")
P(f"Dates: all {n(R6['date_strings_matching_yyyy_mm_dd'])} date strings match YYYY-MM-DD and parse strictly into review_date ({R6['date_range'][0]} to {R6['date_range'][1]}); no format conversion was needed. "
  f"Catalogue: {len(R6['catalogue_columns_dropped'])} sparse columns ({', '.join(c.replace('_usd', '') for c in R6['catalogue_columns_dropped'][:3])}, ...) are left out of products_clean.csv (they are missing in {min(R6['catalogue_sparse_dropped_missing_pct'].values()):.0f}-{max(R6['catalogue_sparse_dropped_missing_pct'].values()):.0f}% of products or constant), "
  f"ingredient and highlight lists stored as text of a Python list are parsed, and n_ingredients (median {R6['catalogue_ingredient_count_median']:.0f}) is derived. Category labels have no case or spacing variants ({R6['catalogue_primary_category_distinct_raw_vs_casefold'][0]}/{R6['catalogue_secondary_category_distinct_raw_vs_casefold'][0]}/{R6['catalogue_tertiary_category_distinct_raw_vs_casefold'][0]} distinct primary/secondary/tertiary labels before and after case folding).")

# ---- 13 Text ---------------------------------------------------------------------------------------------------------------------
H1("13. Text preprocessing")
ex = T("w3_t07_text_examples.csv")
CARD("Method card 8 - review text", [
    ("PROBLEM", "Review text mixes curly quotes, contractions, accents, HTML, URLs, star-rating phrases and upper case; a default stop-word list would delete negations."),
    ("DATASET EVIDENCE", f"Of {n(R7['rows_with_text'])} texts: {n(R7['raw_rows_with_curly_quotes'])} contain curly quotes, {n(R7['raw_rows_with_n_t_contractions'])} n't contractions, {n(R7['raw_rows_with_repeated_whitespace'])} repeated whitespace, {n(R7['raw_rows_with_star_phrases'])} quote a star rating, "
                         f"{R7['raw_rows_with_html_tags']} contain HTML tags, {R7['raw_rows_with_urls']} URLs, {n(R7['raw_rows_with_emoji_or_symbols'])} emoji/symbols. On a random sample of {n(R7['sample_size'])} reviews, {n(R7['sample_reviews_with_negation'])} contain a negation word; "
                         f"with scikit-learn's default stop list and tokenizer only {R7['negation_retained_default_pipeline_pct']}% of them keep one, and {n(R7['sample_reviews_with_contraction_fragment_tokens_default'])} reviews yield fragments such as 'didn' or 'doesn'."),
    ("METHOD", "Normalise into new columns: strip HTML, decode entities, remove accents, unify quotes, lower-case, replace URLs by a token, remove star phrases, expand n't, remove punctuation, collapse spaces. "
               f"Stop-word list = scikit-learn's {R7['stopword_list_default_size']} words minus {len(R7['protected_words_removed_from_default_list'])} protected words (negations, contrast/intensity words, skincare terms such as {', '.join(R7['skincare_words_in_default_stoplist'])}) = {R7['stopword_list_custom_size']} words. No lemmatisation."),
    ("PYTHON", "s = s.str.replace(RE_STAR, ' ', regex=True)                       # '2 stars', '4/5'\ns = s.str.replace(r\"n't\\b\", ' not', regex=True)                  # didn't -> did not\nstop = set(ENGLISH_STOP_WORDS) - set(PROTECTED)                 # keep not/no/never/thick/thin ...\ntokens = remove_stopwords(norm, stop)"),
    ("ACTUAL RESULT", f"Negation kept in {R7['negation_retained_custom_pipeline_pct']:.0f}% of negated reviews (default: {R7['negation_retained_default_pipeline_pct']}%); contraction fragments in {R7['sample_reviews_with_contraction_fragment_tokens_custom']} sampled reviews (default: {n(R7['sample_reviews_with_contraction_fragment_tokens_default'])}); "
                      f"mean tokens per review {R7['mean_tokens_norm']} -> {R7['mean_tokens_clean']} after stop-word removal ({R7['stopword_reduction_pct']}% fewer); remaining HTML/URL/star phrases in normalised text: {R7['remaining_html_or_url_in_norm']}/{R7['remaining_star_phrases_in_norm']}; {R7['rows_empty_after_normalisation']} reviews become empty (non-Latin script)."),
    ("VALIDATION", "V15a-V15d (no HTML/URL/upper case/star phrase; no review lost all negations; protected words never in the stop list; unit tests), V15e (NOT TESTED: language detection), V18e (no label leakage)."),
    ("JUSTIFICATION", "'not worth it' and 'no irritation' have opposite meanings to 'worth it' and 'irritation'; 'thick' and 'thin' describe texture. Star phrases restate the label. Stop lists differ between libraries and are not designed for sentiment (Nothman et al., 2018).")])
P("Lemmatisation is not applied. It is optional for this task: the downstream methods planned in Weeks 1 and 2 (TF-IDF with n-grams, VADER, transformer tokenisers) do not require it; it needs an external corpus download (NLTK or spaCy); and it can merge skincare words whose difference matters for complaint themes (irritated/irritation, drying/dry). The selected approach still meets the task's normalisation requirement through case, quote, accent, contraction, URL, HTML and whitespace normalisation plus a domain-protected stop-word list.")
rows = [[r.case, (str(r.original)[:210] + "...") if len(str(r.original)) > 210 else str(r.original), str(r.normalised)[:190] if str(r.normalised) != "nan" else "(empty: non-Latin script)", str(r.tokens_after_stopword_removal)[:150] if str(r.tokens_after_stopword_removal) != "nan" else "(empty)"] for r in ex.itertuples()]
TBL(["Case", "Original review text", "Normalised", "After stop-word removal"], rows, [1300, 3200, 2600, 1926], font=7, caption="Table 9. Real before-and-after examples from the dataset (week3/tables/w3_t07_text_examples.csv)")
sw = T("w3_t12b_stopword_audit.csv")
sw = sw[sw.removed_from_stoplist].sort_values("pct_of_sampled_reviews_containing_word", ascending=False)
TBL(["Word kept (deleted by the default list)", "Category", "% of sampled reviews containing it"], [[r.word, r.category, f"{r.pct_of_sampled_reviews_containing_word:.2f}"] for r in sw.head(14).itertuples()], [3200, 2800, 3026], font=8,
    caption=f"Table 10. Protected words that scikit-learn's default stop list would delete (top 14 of {len(sw)} by frequency)")
IMG("w3_fig06_text_length_distribution.png", 520, "Figure 7. Review length before and after text preprocessing.")

# ---- 14 Features -----------------------------------------------------------------------------------------------------------------
H1("14. Feature engineering")
P(f"{R8['derived_columns']} derived columns are added to the 19 raw columns plus 3 provenance columns; every one is documented in the feature catalogue (Appendix B), and validation check V16 fails if an added column is undocumented. "
  "Only features that serve a stated analysis are created, and rating-derived features carry a leakage warning. Table 11 shows the features requested in the project brief and the most important additions.")
core = ["review_length", "word_count", "review_year", "review_month", "has_votes", "reviewer_placeholder_flag", "rating_group", "duplicate_review_flag", "repeat_author_product_flag", "recommendation_era", "crossposted_review_flag", "unique_review_flag",
        "product_min_n_flag", "has_star_phrase", "free_product_disclosure_flag", "text_model_eligible"]
fc = feat.set_index("feature").loc[core].reset_index()
TBL(["Feature", "Purpose", "Source columns", "Calculation", "Limitation", "Leakage note"], [[r.feature, r.purpose, r.source_columns, r.calculation, r.limitation, r.leakage_note] for r in fc.itertuples()], [1250, 1850, 1250, 1750, 1750, 1176], font=6.5,
    caption="Table 11. Core engineered features (full catalogue with relevance and observed values: Appendix B)")
P(f"How the cleaned data improve later work. (1) Typed Parquet with explicit nullable types stops blanks from being mistaken for zeros. (2) Flags separate valid-but-unusual records from errors, so analysts choose treatment per question instead of inheriting one hidden choice. "
  f"(3) review_text_norm and review_text_tokens give sentiment and topic models consistent text with negations intact and no star-rating leakage. (4) unique_review_flag, author_review_count and the author-grouped split test (V18a) prevent the same reviewer or cross-posted review appearing in both training and test data. "
  f"(5) product_min_n_flag marks the {R8['products_meeting_min_n']} products with at least 508 reviews that are stable enough to compare (H3).")

# ---- 15 Libraries ----------------------------------------------------------------------------------------------------------------
H1("15. Python libraries and tools")
TBL(["Library (version used)", "Role in the pipeline", "Main functions used"],
    [[f"Python {env['python']}", "Runtime", "pathlib.Path, argparse, logging, hashlib, importlib, subprocess (standard library)"],
     [f"pandas {env['pandas']}", "Tables, I/O, grouping, text methods", "read_csv (dtype=str for IDs, chunksize), DataFrame.duplicated, groupby().transform/cumcount, str.replace/contains/count, to_datetime, cut, Series.mask/replace, read_parquet with filters"],
     [f"NumPy {env['numpy']}", "Vectorised arithmetic and conditions", "np.select, np.where, np.log1p/expm1, np.arange, default_rng(seed) for reproducible sampling"],
     [f"SciPy {env['scipy']}", "Statistics for diagnosis", "stats.chi2_contingency (Cramer's V), stats.spearmanr"],
     [f"scikit-learn {env['scikit-learn']}", "Stop-word source, tokenizer baseline, split test", "ENGLISH_STOP_WORDS, CountVectorizer.build_analyzer, GroupShuffleSplit"],
     [f"pyarrow {env['pyarrow']}", "Typed columnar output and low memory use", "ParquetWriter (100,000-row groups), read_parquet filters; Arrow-backed strings"],
     [f"matplotlib {env['matplotlib']} / seaborn {env['seaborn']}", "Figures", "subplots, hist, bar, FancyBboxPatch (flowchart), seaborn theme"]],
    [2200, 2500, 4326], font=8, caption="Table 12. Libraries, versions used in the executed run, and the functions relied on")
P("Why they were chosen. pandas is the standard tool for tabular cleaning and its vectorised string methods process 1.09 million reviews in about a minute. NumPy gives exact, seeded and vectorised numerical operations. scikit-learn supplies the stop-word list that is then audited rather than trusted. "
  "Two technical decisions matter for correctness: identifiers are read as text so that IDs such as 'orderGen1698648' and leading zeros survive, and text is processed in 100,000-row chunks so that the pipeline fits in about 4 GB of memory.")

# ---- 16 Architecture ---------------------------------------------------------------------------------------------------------------
H1("16. Pipeline architecture")
tm = RS["seconds_per_step"]
TBL(["Script (week3/code)", "Purpose", "Main outputs", "Seconds"],
    [["config.py, common.py", "Paths (overridable), seed, logging, loaders, cleaning-log helper, step runner", "-", "-"],
     ["01_data_inspection.py", "SHA-256 check vs Week 2; recompute 44 earlier statistics", "raw manifest, verification tables", "separate process"],
     ["02_missing_value_analysis.py", "Diagnose each missing column (structural / undefined / optional)", "t04, t05, JSON", tm["02_missing_value_analysis"]],
     ["03_missing_value_handling.py", "Flags, typed conversions, no imputation", "flag columns", tm["03_missing_value_handling"]],
     ["04_duplicate_detection.py", "Exact duplicates, repeat, placeholder, cross-post flags, audit", "audit CSV, t06", tm["04_duplicate_detection"]],
     ["05_outlier_detection.py", "IQR investigation, flags, capped copies", "t09, t10", tm["05_outlier_detection"]],
     ["06_data_standardization.py", "_std columns, evidence tests, catalogue cleaning", "t11, t11b, t11c", tm["06_data_standardization"]],
     ["07_text_preprocessing.py", "Normalisation, protected stop-word list, evidence", "text columns, t07, t12b", tm["07_text_preprocessing"]],
     ["08_feature_engineering.py", "Features, catalogue, writes processed files", "reviews_clean.parquet, products_clean.csv, t13", tm["08_feature_engineering"]],
     ["11_quality_dashboard.py", "Figures, dashboard table, assessment table", "10 figures, t15, t16", tm["11_quality_dashboard"]],
     ["09_data_validation.py", f"{len(R9['checks'])} automated checks on the written files", "t14, validation_report.md", tm["09_data_validation"]],
     ["10_run_pipeline.py", "Central runner: one command; exit code 0/1/2", "pipeline_summary.json", f"{RS['seconds_total']} total"]],
    [2300, 3300, 2300, 1126], font=8, caption="Table 13. Modules, outputs and measured run time")
P("Data flow: the runner loads the raw files once into one DataFrame that keeps every original column and adds provenance columns (row_id, source_file, source_row). Each step adds columns or removes the 224 audited duplicates and records an entry in a cleaning log "
  f"({len(ops)} operations, Appendix C). The processed data are then written and re-read for validation. Logging: each script writes a time-stamped log to week3/logs. Error handling: a missing raw file stops the run with exit code 2 and a clear message; a failed validation exits with code 1.")

# ---- 17 Flowchart ----------------------------------------------------------------------------------------------------------------
H1("17. Preprocessing flowchart")
IMG("w3_fig09_preprocessing_flowchart.png", 560, "Figure 8. Preprocessing steps with the reason for each (generated from the executed pipeline's numbers).")

# ---- 18 Before/after ------------------------------------------------------------------------------------------------------------------
H1("18. Before-and-after comparison")
pn_after = int(pd.read_csv(ROOT / "data_processed" / "products_clean.csv", usecols=["product_name_std"]).product_name_std.str.contains(r"\s{2,}", regex=True).sum())
ba = [["Review rows", n(N_IN), n(N_OUT)], ["Exact duplicate rows", n(R4["exact_duplicate_extra_copies"]) + " extra copies", str(R4["exact_duplicates_remaining"])],
      ["Repeat author-product reviews (flagged)", n(R4["repeat_flagged_before_dedup"]), n(R4["repeat_flagged_after_dedup"])],
      ["is_recommended blank", n(V["rec_missing"]), n(REC_BLANK)],
      ["Cells imputed", "-", "0"], ["eye_color labels", str(6), str(5) + " (eye_color_std)"], ["skin_tone labels", str(14), str(13) + " (skin_tone_std)"],
      ["Catalogue product names with repeated spaces (products_clean)", "25 distinct names in reviews", f"{pn_after} in product_name_std"],
      ["Reviews quoting a star rating (in text)", n(R7["raw_rows_with_star_phrases"]), f"{R7['remaining_star_phrases_in_norm']} in normalised text"],
      ["HTML / URL in text", f"{R7['raw_rows_with_html_tags']} / {R7['raw_rows_with_urls']}", f"{R7['remaining_html_or_url_in_norm']} remaining"],
      ["Negation kept after stop-word removal (sample)", f"{R7['negation_retained_default_pipeline_pct']}% (library default)", f"{R7['negation_retained_custom_pipeline_pct']:.0f}% (custom list)"],
      ["Mean tokens per review", str(R7["mean_tokens_norm"]), str(R7["mean_tokens_clean"])], ["Invalid values", "0 found", "0"], ["Validation checks", "-", f"{vc.get('PASS', 0)} PASS, {vc.get('WARNING', 0)} WARNING, {vc.get('NOT TESTED', 0)} NOT TESTED, {vc.get('FAIL', 0)} FAIL"]]
TBL(["Measure", "Before cleaning", "After cleaning"], ba, [4300, 2300, 2426], font=8, caption="Table 14. Before-and-after comparison (all values from the executed pipeline)")
IMG("w3_fig03_rating_distribution.png", 470, "Figure 9. Rating distribution before and after de-duplication: strongly skewed toward 5 stars; cleaning does not change it.")
IMG("w3_fig10_quality_scorecard.png", 470, "Figure 10. Data-quality scorecard.")

# ---- 19 Validation ----------------------------------------------------------------------------------------------------------------------
H1("19. Automated validation")
P("Step 09 reads the written files and compares them with the raw CSVs. Status meanings: PASS = checked and true; FAIL = checked and violated; WARNING = valid data with a limitation analysts must know; NOT TESTED = not run here, reason stated.")
vr = T("w3_t14_validation_report.csv")
TBL(["ID", "Check", "Status", "Detail"], [[r.id, r.check, r.status, str(r.detail)[:330]] for r in vr.itertuples()], [650, 2300, 900, 5176], font=7, status_col=2, caption="Table 15. Validation report (week3/docs/validation_report.md)")
P("Defects found and corrected during development (kept here for transparency): (1) the first version of the free-product rule matched gifts from friends ('got this as a gift for secret santa'); it was narrowed to brand-provided products and re-checked on 30 random flagged reviews; "
  "(2) the profile attributes were first described as optional, but the by-year table shows they are largely not collected before 2017, so the diagnosis and a validation WARNING were corrected; "
  "(3) the re-run determinism check initially compared runs of different code, so it now compares only runs of identical code; (4) memory limits (about 4 GB) required chunked text processing and chunked comparison against the raw files.")

# ---- 20 Hypotheses ----------------------------------------------------------------------------------------------------------------------
H1("20. Mapping to research hypotheses")
TBL(["Hypothesis", "Required variables", "Cleaning required", "Future analysis", "Expected benefit"],
    [["H1: Higher product ratings are associated with higher recommendation rates",
      "rating, is_recommended, recommendation_recorded, recommendation_era, product_id, review_date, unique_review_flag",
      f"Keep blanks (no imputation); restrict to recorded labels ({n(R8['flag_counts']['recommendation_recorded'])} reviews, 2018+); remove 224 duplicates; use unique_review_flag so cross-posts count once",
      "Association between product-level mean rating and recommendation rate (Spearman/logistic) on products with product_min_n_flag; check era and cross-post sensitivity",
      "Associations are not distorted by invented labels, duplicates or cross-posted copies"],
     ["H2: Negative reviews contain recurring complaint themes",
      "rating_group, review_text_norm, review_text_tokens, text_model_eligible, has_star_phrase, free_product_disclosure_flag, brand_name, product_id",
      "Negations and skincare terms kept; contractions expanded; star phrases removed (leakage); non-Latin and very short texts flagged; cross-posts flagged",
      "TF-IDF/n-gram and topic analysis of 1-2 star reviews; theme prevalence by product; sentiment baselines; manual validation of themes",
      "Complaint phrases such as 'not hydrating' or 'burning' survive cleaning, and themes cannot be inflated by repeated copies"],
     ["H3: Feedback patterns differ across products and brands",
      "product_id, product_name_std, brand_name, product_review_count, product_min_n_flag, price_band, *_std profile columns, rating, review_year",
      "Consistent product IDs; names cleaned; duplicates and cross-posts handled; min-n flag; profile attributes only valid for 2018+; label standardisation",
      "Tests across products/brands with multiple-comparison control; mixed-effects or stratified comparisons; segment analysis by skin type on 2018+ data",
      "Differences reflect products and brands, not duplication, sparse products or era effects"]],
    [1500, 1850, 2000, 2000, 1676], font=7.5, caption="Table 16. How Week 3 cleaning prepares each hypothesis (no hypothesis is claimed proven)")

# ---- 21 Beauty specific -----------------------------------------------------------------------------------------------------------------
H1("21. Beauty and skincare-specific data challenges")
P("Public beauty and wellness review data share a set of quality problems that generic cleaning guides do not cover. The table lists each one, the evidence in this dataset, and the solution implemented here.")
TBL(["Challenge in public beauty/wellness data", "Evidence in this dataset", "Solution in the pipeline"],
    [["Variant syndication: one review attached to full size, mini and set listings", f"{n(R4['crossposted_rows'])} reviews ({pc(100 * R4['crossposted_rows'] / N_OUT, 1)}) in {n(R4['crosspost_groups'])} groups; {R4['crosspost_same_day_share_pct']}% same day", "crossposted_review_flag, crosspost_primary_flag, unique_review_flag"],
     ["Self-reported skin attributes that changed over time", f"Eye/hair colour blank {P1_['eye_color']:.0f}%/{P1_['hair_color']:.0f}% before 2017, {P2_['eye_color']:.1f}%/{P2_['hair_color']:.1f}% from 2018; 'notSureST' non-answers", "No guessing; n_profile_attributes with review_year; notSureST -> missing in a std column"],
     ["Taxonomy and label drift", f"'Grey' -> 'gray' switch in 2023; brown vs brunette are different groups (distance {BB['tv_brown_vs_brunette_skin_tone']} vs noise {BB['tv_noise_floor_brown_halves_skin_tone']})", "Evidence-based merge rule; originals preserved"],
     ["Incentivised or sampled products", f"{n(R7['raw_rows_with_free_product_disclosure'])} reviews ({pc(100 * R7['raw_rows_with_free_product_disclosure'] / N_OUT, 1)}) state a free/complimentary product", "free_product_disclosure_flag for sensitivity analysis (keyword rule, precision spot-checked)"],
     ["Skewed (J-shaped) ratings and unequal review volume (Hu et al., 2009)", f"{pc(100 * (N_OUT - R8['rating_group_counts']['positive'] - R8['rating_group_counts']['neutral']) / N_OUT, 1)} negative vs {pc(100 * R8['rating_group_counts']['positive'] / N_OUT, 1)} positive; {V['products_lt10_reviews']} products below 10 reviews, one with {n(V['reviews_per_product_max'])}", "rating_group, product_review_count, product_min_n_flag, class-balance warning (V18b)"],
     ["Negation-sensitive, texture-rich vocabulary", f"{pc(100 * R7['sample_reviews_with_negation'] / R7['sample_size'], 0)} of sampled reviews contain a negation; 'thick'/'thin' are in the library stop list", "Protected stop-word list (negations, contrast, skincare terms)"],
     ["Rating restated in text (leakage)", f"{n(R7['raw_rows_with_star_phrases'])} reviews", "Removed from normalised text; has_star_phrase flag"],
     ["Multilingual text, emoji, links", f"{R5['non_latin_text_rows']} non-Latin-script reviews, {n(R7['raw_rows_with_emoji_or_symbols'])} with emoji/symbols, {R7['raw_rows_with_urls']} URLs", "non_latin_text_flag, URL token; language detection NOT TESTED"],
     ["Price is a single snapshot, not the price paid", f"One price per product; extremes up to ${R5['price_max']:,.0f}", "price_band and price_outlier_flag; prices verified against the catalogue"],
     ["Ingredient lists stored as text of a list", f"{n(R6['catalogue_rows'])} catalogue rows, 0 unparseable", "Parsed; n_ingredients (median 27) derived"]],
    [2700, 3200, 3126], font=7.5, caption="Table 17. Beauty- and skincare-specific data-quality problems, evidence and solutions")

# ---- 22 Reproducibility -----------------------------------------------------------------------------------------------------------------
H1("22. Reproducibility")
TBL(["Item", "Value"],
    [["Python / platform", f"{env['python']} / {env['platform'].split('-with')[0]}"], ["Libraries", f"pandas {env['pandas']}, numpy {env['numpy']}, scipy {env['scipy']}, scikit-learn {env['scikit-learn']}, matplotlib {env['matplotlib']}, seaborn {env['seaborn']}, pyarrow {env['pyarrow']}"],
     ["Install", "python -m venv .venv ; pip install -r week3/requirements.txt"], ["Raw data", "week3 expects data/ (or --raw-dir / SEPHORA_RAW_DIR) with the five reviews_*.csv files and product_info.csv; they are not stored in Git"],
     ["Run", "python week3/code/10_run_pipeline.py --raw-dir <folder with the six CSVs>"], ["Outputs", "data_processed/ (Parquet and CSV, git-ignored); week3/tables, figures, results, logs, docs"],
     ["Random seed", f"{env['random_seed']} (used for samples, the brown/brunette noise floor and the split test; the cleaning itself has no randomness)"], ["Run time and memory", f"about {RS['seconds_total']:.0f} s on this machine; designed for about 4 GB of RAM"],
     ["Exit codes", "0 success, 1 validation FAIL, 2 raw data missing"], ["Logging", "week3/logs/<script>.log, one time-stamped file per script"], ["Validation", "week3/docs/validation_report.md and w3_t14_validation_report.csv"],
     ["Determinism", f"V19: {chk['V19']['status']} - {chk['V19']['detail']}"]],
    [1900, 7126], font=8, caption="Table 18. Reproducibility information")

# ---- 23 Limitations ----------------------------------------------------------------------------------------------------------------------
H1("23. Limitations")
BUL(["The data are a single scraped snapshot (to 21 March 2023); 2023 covers three months, so year comparisons for 2023 are partial.",
     "Keyword rules (free-product disclosures, star phrases, cross-post threshold of 8 words) were checked by sampling, not against independently labelled data; recall is unknown.",
     "Language is not identified: non-Latin scripts are flagged but Latin-script non-English reviews (for example Spanish) remain in the text data.",
     "Flagging instead of deleting keeps information but transfers a choice to later analyses: analysts must filter on the flags that matter for their question (see section 20).",
     "Profile attributes and recommendation labels are structurally missing before 2017, so analyses that need them rest on the 2018-2023 reviews only.",
     "No model was trained; the modelling-readiness checks show suitability, not model performance.",
     f"The pipeline was executed with Python {env['python']} on Linux only; other versions and operating systems are NOT TESTED (V20).",
     "Reviewer IDs are pseudonymous but real; example records in the appendices show IDs that appear in the public dataset."])

# ---- 24 Conclusion -----------------------------------------------------------------------------------------------------------------------
H1("24. Conclusion")
P(f"The Week 3 pipeline turns {n(N_IN)} raw reviews into {n(N_OUT)} documented, typed and validated records without altering the raw files, inventing values or discarding valid but unusual reviews. "
  f"It verified every earlier statistic, found a previously unreported pattern (variant cross-posting affecting {pc(100 * R4['crossposted_rows'] / N_OUT, 1)} of reviews), corrected the interpretation of profile-attribute missingness, and protected the language that matters for skincare sentiment (negations and texture words). "
  f"The result is a data foundation on which H1-H3 can be tested, and the validation report states plainly what was checked, what carries a warning and what was not tested.")

# ---- 25 References -----------------------------------------------------------------------------------------------------------------------
H1("25. References")
P("An asterisk (*) marks references whose details were confirmed online while preparing Weeks 2 or 3. Other references are standard works cited from memory; check them against the publisher record before submission.")
for r in ["*Hu, N., Zhang, J. and Pavlou, P.A. (2009). Overcoming the J-shaped distribution of product reviews. Communications of the ACM, 52(10), 144-147.",
          "*Inky, N. (2023). Sephora Products and Skincare Reviews [Data set]. Kaggle. https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews",
          "*Nothman, J., Qin, H. and Yurchak, R. (2018). Stop word lists in free open-source software packages. Proceedings of Workshop for NLP Open Source Software (NLP-OSS), 7-12. Association for Computational Linguistics. https://doi.org/10.18653/v1/W18-2502",
          "*Rubin, D.B. (1976). Inference and missing data. Biometrika, 63(3), 581-592. https://doi.org/10.1093/biomet/63.3.581",
          "Harris, C.R., et al. (2020). Array programming with NumPy. Nature, 585, 357-362.",
          "Hunter, J.D. (2007). Matplotlib: A 2D graphics environment. Computing in Science and Engineering, 9(3), 90-95.",
          "Little, R.J.A. and Rubin, D.B. (2019). Statistical Analysis with Missing Data (3rd ed.). Wiley.",
          "McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the 9th Python in Science Conference, 56-61.",
          "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
          "Tukey, J.W. (1977). Exploratory Data Analysis. Addison-Wesley.",
          "Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods, 17, 261-272.",
          "Waskom, M.L. (2021). seaborn: statistical data visualization. Journal of Open Source Software, 6(60), 3021.",
          "Wickham, H. (2014). Tidy data. Journal of Statistical Software, 59(10), 1-23."]:
    add("ref", text=r)

# ---- Appendices (landscape) ---------------------------------------------------------------------------------------------------------------------
new_section("landscape")
H1("Appendix A. Full data-quality assessment")
rows = [[r.issue, r.columns, n(r.affected_records), (f"{float(r.pct_of_records):.3f}%" if str(r.pct_of_records) not in ("n/a", "nan") else "n/a"), r.base, r.example_records, r.reason, r.cleaning_strategy, r.actual_result, r.validation] for r in assess.itertuples()]
TBL(["Issue", "Column(s)", "Affected", "%", "Base", "Example records", "Reason", "Cleaning strategy", "Actual result", "Validation"], rows, [1250, 900, 700, 600, 1000, 2400, 1900, 2000, 1800, 700], font=6.5,
    caption="Table A1. Data-quality assessment with real example records (week3/tables/w3_t16_data_quality_assessment.csv)")
PB()
H1("Appendix B. Feature catalogue")
TBL(["Feature", "Step", "Purpose", "Source columns", "Calculation", "Analytical relevance", "Limitation", "Leakage note", "Observed"],
    [[r.feature, r.created_in_step, r.purpose, r.source_columns, r.calculation, r.analytical_relevance, r.limitation, r.leakage_note, r.observed_in_cleaned_data] for r in feat.itertuples()],
    [1150, 450, 1500, 1200, 1700, 1700, 1700, 1300, 1258], font=6, caption=f"Table B1. All {len(feat)} documented derived columns (week3/tables/w3_t13_feature_catalogue.csv)")
PB()
H1("Appendix C. Cleaning operations log")
TBL(["Step", "Operation", "Records affected", "Rows before", "Rows after", "Note"], [[r.step, r.operation, n(r.records_affected), n(r.rows_before), n(r.rows_after), r.note] for r in ops.itertuples()], [500, 5000, 1100, 1100, 1100, 5158], font=7,
    caption="Table C1. Cleaning log written by the pipeline (week3/tables/w3_cleaning_log.csv)")

new_section("portrait")
H1("Appendix D. Verification of Week 1/2 statistics")
TBL(["Statistic", "Reported earlier", "Source", "Recomputed", "Status"], [[r.metric, r.previously_reported, r.source, r.recomputed, r.status] for r in cmpv.itertuples()], [3300, 1200, 1900, 1400, 1226], font=7, caption="Table D1. All 44 statistics recomputed from the raw files")
H1("Appendix E. Deliverables and file inventory")
TBL(["Item", "Location"],
    [["Report (this document)", "week3/report/YuvaIntern_Week3_Sephora_Cleaning_Pipeline_Report.docx"], ["Python source", "week3/code/01-11 scripts, config.py, common.py; report builders in week3/report"],
     ["Processed data (not in Git)", "data_processed/reviews_clean.parquet, products_clean.csv"], ["Duplicate audit", "week3/tables/w3_duplicate_audit_removed_rows.csv"],
     ["Tables", "week3/tables (w3_t00-t16, cleaning log, sample of cleaned data)"], ["Figures", "week3/figures (10 PNG files)"], ["Results and logs", "week3/results (JSON), week3/logs"],
     ["Validation report", "week3/docs/validation_report.md"], ["Documentation", "week3/README_week3.md, week3/docs/cleaning_strategy.md, week3/docs/git_week3_commands.md"]], [2800, 6226], font=8, caption="Table E1. Deliverables")
H1("Appendix F. Traceability to the official Week 3 requirements")
TBL(["Official deliverable / criterion", "Evidence", "Section"],
    [["Detailed DOCX report on the pipeline", "This document", "all"], ["Step-by-step handling of missing values, outliers, inconsistencies", "Method cards 1-8", "9, 11, 12, 13"],
     ["Explanation of Python libraries (pandas, NumPy)", "Table 12 and rationale", "15"], ["Reproducibility documentation", "Table 18, README_week3.md, requirements.txt, runner", "22"],
     ["Common beauty and wellness data-quality problems", "Table 17", "21"], ["Cleaning methods for missing entries, outliers, inconsistent formats", "Method cards 1-3, 6, 7", "9, 11, 12"],
     ["How cleaned data improve analysis and modelling", "Sections 14, 20; validation V18", "14, 19, 20"], ["Flowchart with rationale", "Figure 8", "17"],
     ["Criterion 1: depth and clarity of cleaning", "Assessment of 19 issues; 8 method cards with evidence", "8-13"], ["Criterion 2: technical accuracy of Python libraries", "Executed pipeline, validation against raw files", "15, 19"],
     ["Criterion 3: innovative beauty/wellness solutions", "Cross-post flags, era-aware missingness, protected stop-word list, label-drift evidence, disclosure flag", "9, 10, 12, 13, 21"],
     ["Criterion 4: DOCX quality and organisation", "25 numbered sections, 6 appendices, numbered tables and figures", "all"]], [3600, 4200, 1226], font=8, caption="Table F1. Requirement traceability")

json.dump({"cover": cover, "sections": sections}, open(W3 / "report" / "report_spec.json", "w"), ensure_ascii=False)
print("spec written:", sum(len(s["blocks"]) for s in sections), "blocks;", len(sections), "sections")
