# Git commands for the Week 3 branch (run ONLY after Week 1 and Week 2 are verified on `main`)

Nothing here uses --force, deletes files, or merges. Review each output before the next command.

```bash
cd sephora-customer-review-analysis          # your local clone
git checkout main
git pull origin main                          # must say "Already up to date" and week2/ must exist
ls week2                                      # sanity check: Week 2 is present on main

git checkout -b week3-data-cleaning           # separate Week 3 branch

# copy the submission folder's week3/ directory into the repository root, then:
git status                                    # expect only new files under week3/ (and optionally requirements)
git check-ignore -v data_processed/reviews_clean.parquet   # must print a .gitignore rule (large data stays out)
du -sh week3                                  # expect well under 100 MB; no single file near 100 MB

git add week3/code week3/README_week3.md week3/requirements.txt
git commit -m "Week 3: modular cleaning pipeline (steps 01-11), config and README"

git add week3/tables week3/results week3/logs week3/docs
git commit -m "Week 3: executed results, tables, logs, validation report, duplicate audit"

git add week3/figures week3/report
git commit -m "Week 3: figures and DOCX report"

git push -u origin week3-data-cleaning        # first push of the new branch; never push --force
```

Open a pull request on GitHub if you wish, but do NOT merge into `main` until you have reviewed it.
