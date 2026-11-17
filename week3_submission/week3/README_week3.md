# Week 3 - Data Cleaning and Preprocessing Pipeline (Sephora Customer Review Analysis)

YuvaIntern Data Science with Python Analyst Internship, Week 3. This folder extends the existing project; Week 1 and Week 2 are untouched.

## What it does
Reads the original six Sephora CSV files (read-only), verifies them against the Week 2 checksums, cleans and standardises them,
writes typed processed data, produces tables, figures and a validation report. No values are imputed; raw files are never modified.

## Folder structure
```
week3/
  code/       config.py, common.py, 01_data_inspection.py ... 09_data_validation.py, 10_run_pipeline.py, 11_quality_dashboard.py
  results/    JSON results of every step, raw-file manifest, pipeline_summary.json
  tables/     w3_t00 ... w3_t16, cleaning log, duplicate audit (removed rows), sample of cleaned data
  figures/    w3_fig01 ... w3_fig10 (PNG)
  logs/       one time-stamped log per script
  docs/       cleaning_strategy.md, validation_report.md, git_week3_commands.md, final_evaluator_audit.md
  report/     DOCX report, build_report.py (content from results), render_docx.js (layout)
data_processed/   (repository root, git-ignored)  reviews_clean.parquet, products_clean.csv
```

## Requirements
- Python 3.12.3 (tested). Exact tested library versions are in `week3/requirements.txt`; other versions are NOT TESTED.
- About 4 GB of RAM; the full run took about 241 s on the development machine.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r week3/requirements.txt
```

## Data
Download the Kaggle dataset "Sephora Products and Skincare Reviews" (Inky, 2023) and place these six files in `data/` at the repository root
(or elsewhere and pass `--raw-dir`): five files whose names contain `reviews_` (0-250, 250-500, 500-750, 750-1250, 1250-end) and `product_info.csv`.
The SHA-256 of each file is checked against `week2/tables/t00_file_checksums.csv`. Raw data are not stored in Git.

## Run everything with one command
```bash
python week3/code/10_run_pipeline.py --raw-dir data
```
Optional environment variables: `SEPHORA_RAW_DIR`, `SEPHORA_PROCESSED_DIR`. Exit codes: 0 = finished without a failed check, 1 = a validation check FAILED, 2 = raw data missing.
A single step (with the steps it depends on) can be run as, for example, `python week3/code/05_outlier_detection.py --raw-dir data`.

## Build the report
```bash
python week3/report/build_report.py     # reads the executed results and writes report_spec.json
node week3/report/render_docx.js        # needs the 'docx' npm package; writes the DOCX
```

## Validation
`week3/docs/validation_report.md` lists every check with PASS / FAIL / WARNING / NOT TESTED. Random seed: 42. The cleaning has no randomness;
the seed is used for samples, the brown/brunette noise floor and the split-readiness test. Running the same code twice produced the same fingerprint of all non-text output columns (check V19).
