"""STEP 03 - Missing-value treatment (policy driven; NO imputation).

Decision per column (reasons come from the diagnosis in step 02):
  is_recommended  -> leave blank; add recommendation_recorded + recommendation_era flags.
                     Generating labels would invent customer opinions.
  helpfulness     -> leave blank (undefined when there are no votes); add has_votes flag so
                     'zero votes' is never confused with 'unknown'.
  review_text     -> keep the row (rating, brand, product analyses stay valid); has_text flag
                     excludes it from text tasks only.
  review_title    -> optional; keep blank, add has_title.
  skin/eye/hair   -> self-reported profile, largely not collected before 2017 (step 02 table) and optional
                     afterwards; keep blank (a guessed skin type would be a fabricated personal
                     characteristic); add n_profile_attributes (read it together with review_year).
Also performs the type conversions the later steps need (dates, nullable integer label).
"""
import numpy as np
import pandas as pd

import config
from common import log_op


def run(ctx):
    df = ctx["df"]
    n = len(df)
    before_missing = int(df[["is_recommended", "helpfulness", "review_text", "review_title"] + config.LABEL_COLS].isna().sum().sum())

    # type conversions (values unchanged)
    df["review_date"] = pd.to_datetime(df["submission_time"], format="%Y-%m-%d", errors="raise")
    df["is_recommended"] = df["is_recommended"].astype("Int8")          # 1 / 0 / <NA>, never filled
    log_op(ctx, "03", "Parse submission_time to datetime (review_date); is_recommended to nullable Int8", n, n, n,
           "No value changed; strict parsing raised no error")

    # flags that make each missingness mechanism explicit
    df["recommendation_recorded"] = df["is_recommended"].notna()
    yr = df["review_date"].dt.year
    df["recommendation_era"] = np.select([yr < 2017, yr == 2017], ["2008-2016 (not collected)", "2017 (partial)"], "2018+ (recorded)")
    df["has_votes"] = df["total_feedback_count"] > 0
    df["helpfulness_defined"] = df["helpfulness"].notna()
    df["has_text"] = df["review_text"].notna()
    df["has_title"] = df["review_title"].notna()
    df["n_profile_attributes"] = df[config.LABEL_COLS].notna().sum(axis=1).astype("int8")
    log_op(ctx, "03", "Add missingness flags (recommendation_recorded, recommendation_era, has_votes, helpfulness_defined, has_text, has_title, n_profile_attributes)",
           n, n, n, "Flags only; original columns untouched")

    assert (df.helpfulness_defined == df.has_votes).all(), "helpfulness must be defined exactly when votes exist"
    log_op(ctx, "03", "Decision: is_recommended left missing (no imputation)", int(df.is_recommended.isna().sum()), n, n,
           "Structural absence before 2017; see step 02")
    log_op(ctx, "03", "Decision: helpfulness left missing where there are 0 votes", int((~df.has_votes).sum()), n, n,
           "Undefined, not unknown")
    log_op(ctx, "03", "Decision: rows without review_text retained for non-text analysis", int((~df.has_text).sum()), n, n,
           "Excluded from text tasks via has_text")
    after_missing = int(df[["is_recommended", "helpfulness", "review_text", "review_title"] + config.LABEL_COLS].isna().sum().sum())
    ctx["stats"]["missing_handling"] = {"missing_cells_before": before_missing, "missing_cells_after": after_missing,
                                        "imputed_cells": before_missing - after_missing}
    ctx["log"].info("cells filled by imputation: %d (policy: none)", before_missing - after_missing)


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(3)
