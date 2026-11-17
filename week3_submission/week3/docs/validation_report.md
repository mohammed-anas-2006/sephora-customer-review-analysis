# Week 3 validation report

Run on 2026-11-16 01:37; 31 checks: NOT TESTED 2, PASS 24, WARNING 5

| ID | Check | Status | Detail |
|---|---|---|---|
| V01 | Output files exist | **PASS** | 7/7 data/table/result files present; 10 figures present |
| V02 | Processed files can be loaded | **PASS** | reviews_clean.parquet 1,094,187 rows x 73 columns; products_clean.csv 8,494 rows |
| V03 | Required columns present | **PASS** | 37/37 required columns |
| V04 | Data types are correct | **PASS** | rating int, review_date datetime, flags bool, is_recommended Int8 in {0,1,NA}, ids text, row_id unique |
| V05 | Ratings within 1-5 and complete | **PASS** | min 1, max 5, missing 0 |
| V06 | Product IDs handled consistently | **PASS** | 2,351 product IDs; all in catalogue: True; max names/brands per ID: 1; max prices per ID: 1; all match 'P<digits>': True |
| V07 | Exact duplicates removed | **PASS** | 0 duplicated rows (18 raw columns) in the processed data |
| V10 | Original columns unchanged for every retained row | **PASS** | 1,094,187 retained rows compared with the raw files on 19 original columns; value differences: 0 |
| V08 | Row counts reconcile (input - removed = output) | **PASS** | 1,094,411 input - 224 removed (audit file) = 1,094,187 output; rows absent from output vs raw files: 224; every audit row points to a retained row: True |
| V09 | Missing values measured and not imputed | **PASS** | is_recommended missing 167,873 (raw 167,988 minus 115 in removed duplicates = 167,873); cells imputed: 0 |
| V11 | Zero votes distinguished from missing helpfulness | **PASS** | helpfulness missing exactly when total_feedback_count = 0: True; 561,466 undefined rows |
| V12 | Invalid values detected | **PASS** | {'price<=0': 0, 'negative votes': 0, 'pos+neg!=total': 0, 'helpfulness outside 0-1': 0, 'date outside 2008-2023': 0} |
| V13 | Repeat-review and placeholder flags | **PASS** | repeat author-product flag: 5,525 before dedup, 5,301 after (= 5,525 - 224); placeholder rows flagged 64 |
| V14 | Standardisation preserves originals | **PASS** | eye_color_std has no 'Grey' (original keeps 4,859); hair_color_std keeps both 'brown' and 'brunette'; skin_tone_std has no 'notSureST' (original keeps 70) |
| V15a | Text normalisation leaves no HTML, URL, upper case or star phrase | **PASS** | remaining: {'upper': 0, 'html': 0, 'url': 0, 'star': 0, 'neg_lost': 0, 'empty_unflagged': 0} |
| V15b | Negations preserved in the stop-word-reduced text | **PASS** | 706,466 reviews contain a negation word; reviews that lost all negations after stop-word removal: 0 |
| V15c | Protected terms never in the stop-word list; unit tests | **PASS** | protected words found in stop list: none; unit-test outputs: ['did not work not worth', 'no irritation never burning', 'not use too thick not hydrating', 'gave visit urltoken creme'] |
| V15d | Empty normalised texts are explained | **PASS** | rows with text but empty normalised text and no non-Latin/very-short flag: 0 |
| V15e | Language detection | **NOT TESTED** | No language-identification library was used; Latin-script non-English reviews (e.g. Spanish) are not separated, only non-Latin scripts are flagged |
| V16 | Feature values are consistent and every added column is documented | **PASS** | value checks ok: True; derived columns 51, documented 54, undocumented none |
| V17 | Raw files unchanged since step 01 (SHA-256) and equal to Week 2 | **PASS** | 6/6 files identical to the step-01 manifest; manifest matches Week 2 checksums: True |
| V18a | Author-grouped train/test split has no reviewer overlap | **PASS** | 970,730 eligible reviews, 776,060 train / 194,670 test, reviewer groups shared: 0; largest rating-group share gap 0.18 percentage points (seed 42) |
| V18b | Class balance for sentiment/rating modelling | **WARNING** | negative (1-2 star) share 10.4%, neutral 7.5%, positive 82.1%: use stratified splits, class weights and macro-F1/PR-AUC |
| V18c | Recommendation label availability for H1 | **WARNING** | is_recommended exists for 84.7% of reviews, almost all from 2018 onward; H1 must be tested on recorded reviews only and era-checked |
| V18f | Profile attributes for H3 segment analysis | **WARNING** | eye/hair/skin-tone/skin-type are blank in 100%/100%/73%/50% of 2008-2016 reviews but 4.3%/6.1%/4.2%/1.8% from 2018: segment analyses must use 2018+ (or control for era) |
| V18d | Time-based split feasible | **PASS** | reviews per year 2021/2022/2023: 201,986/192,212/49,531 (2023 covers January-March only) |
| V18e | Label leakage from review text | **PASS** | 26,849 raw reviews quote a star rating; star phrases remaining in normalised text: 0 |
| V19 | Deterministic re-run (same input + same code -> same output) | **PASS** | fingerprint of all non-text output columns identical to the previous run of the same code (code hash 2d8a17f67e399279; 2 runs of this code) |
| V20 | Portability to other Python versions / operating systems | **NOT TESTED** | executed only with Python 3.12 on Linux; see README for the tested library versions |
| V21 | Outliers | **WARNING** | 910 rows carry an outlier flag; all were retained after investigation (no invalid values), analysts can filter with the flags |
| V22 | Free-product disclosure flag accuracy | **WARNING** | keyword rule; in a random spot check of 30 flagged reviews (seed 7) all 30 stated that a brand-provided free/complimentary/sample product was received, but the check was read by the pipeline author, it measures precision only (recall unknown) and is not an independent labelled test |