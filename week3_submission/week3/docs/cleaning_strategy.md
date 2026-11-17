# Week 3 cleaning strategy (decided before the pipeline was executed)

Principles: (1) raw files are read-only; (2) never invent data (no imputation of opinions, labels or profile attributes);
(3) remove only what carries no information, flag what is merely unusual; (4) every merge needs evidence; (5) keep originals
next to standardised columns; (6) every operation is logged and re-checked by an automated validation step.

| Issue | Policy | Why |
|---|---|---|
| Missing `is_recommended` | Leave blank, flag `recommendation_recorded`, `recommendation_era` | A blank is not an opinion; the field was introduced later |
| Missing helpfulness | Leave blank, flag `has_votes` | Undefined when there are no votes |
| Missing review text / title | Keep row, flag `has_text`, `has_title` | Rating, brand and product analyses stay valid |
| Missing profile attributes | Leave blank, count `n_profile_attributes` | Self-reported; guessing a person's skin type is fabrication |
| Exact duplicates (18 raw columns identical) | Remove later copies; audit file | No information in the copy |
| Repeat author-product reviews | Flag only (before and after deduplication) | May be legitimate re-reviews |
| Placeholder reviewer IDs | Flag only | The review is real; the identity is not |
| Variant cross-posts (same author + text, 2+ product IDs) | Flag, mark primary copy | Counts and independence change, but each row is a real product listing |
| Outliers | Investigate (Tukey fences on log scale), then flag; remove only invalid values | Long reviews, viral votes and luxury prices are real |
| `Grey` vs `gray` | Merge in `eye_color_std` | Spelling variant of one word |
| `brown` vs `brunette` | Merge only if profiles are indistinguishable and labels not used side by side | Different words; tested with total-variation distance |
| `notSureST` | Missing in `skin_tone_std`, flagged | A non-answer, not a tone |
| Text | Normalise into new columns, protect negations and skincare terms, no lemmatisation, remove star phrases | Keeps meaning, prevents label leakage |
| Models | None trained in Week 3 | Task is preparation; readiness checks only |
