"""STEP 07 - Text preprocessing of review_text and review_title.

The ORIGINAL text is never altered. Three new columns are added:
  review_text_norm    normalised text (HTML, URLs, spelling of quotes/accents, contractions, star phrases, case,
                      punctuation, whitespace); all words kept, so it suits VADER, transformers and phrase search.
  review_text_tokens  review_text_norm with stop words removed; suits bag-of-words / TF-IDF / topic models.
  review_title_norm   the same normalisation for titles.

Design decisions (each one is justified by evidence from the data and logged in the tables):
  * Contractions are expanded BEFORE punctuation is removed: "didn't" -> "did not". Default tokenisers split it
    into "didn" + "t", losing the negation and leaving a meaningless token (the Week 2 pilot showed
    "wouldn" and "didn" among its most informative n-grams).
  * The stop-word list starts from scikit-learn's English list and REMOVES protected words from it:
    negations (no, not, never, nothing, none, cannot, without, ...), contrast/intensity words (but, however, very, too,
    ...) and skincare terms (thin, thick, dry, oily, sensitive, irritation, burning, acne, redness, ...).
    Stop-word lists differ between libraries and are not designed for sentiment (Nothman et al., 2018).
  * Star-rating phrases ("2 stars", "4/5", "five stars") are removed from the normalised text: they restate the
    label and would leak the target into any rating or sentiment model (Week 2 issue Q15). The flag has_star_phrase
    records where it happened.
  * Lemmatisation is NOT applied: it is optional for the task (see README / report). TF-IDF with bigrams, VADER and
    transformer tokenisers do not need it, it needs a corpus download (NLTK/spaCy) and it can blur skincare
    distinctions ("drying"/"dry", "irritated"/"irritation") that matter for complaint themes.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

import config
from common import log_op, write_json

NEGATIONS = ["no", "not", "nor", "never", "none", "nobody", "nothing", "nowhere", "neither", "cannot", "without", "hardly", "barely"]
CONTRAST_INTENSITY = ["but", "however", "although", "though", "yet", "nevertheless", "very", "too", "so", "more", "most", "much",
                      "less", "least", "enough", "almost", "quite", "only", "even", "still"]
SKINCARE = ["dry", "dryness", "oily", "oiliness", "greasy", "sensitive", "sensitivity", "irritation", "irritated", "irritating", "burning",
            "burn", "burns", "stinging", "sting", "stings", "acne", "breakout", "breakouts", "redness", "red", "rash", "rashes", "itchy",
            "itch", "flaky", "flaking", "peeling", "sticky", "thick", "thin", "heavy", "light", "tight", "tightness", "pilling", "residue",
            "fragrance", "scent", "smell", "clog", "clogged", "pores", "hydrating", "moisturizing", "dull", "glow", "sunburn", "allergic",
            "allergy", "reaction", "hives", "swelling", "swollen", "cystic", "whitehead", "whiteheads", "blackhead", "blackheads", "eczema",
            "rosacea", "scars", "wrinkles", "bumps", "texture", "oil", "cream", "serum", "mild", "harsh", "gentle", "soft", "smooth"]
PROTECTED = {w: c for c, ws in (("negation", NEGATIONS), ("contrast/intensity", CONTRAST_INTENSITY), ("skincare term", SKINCARE)) for w in ws}

# regular expressions (RE2-compatible: no look-around, no back-references)
RE_HTML = r"<[^>]*>"
RE_QUOTE = "[\u2018\u2019\u201b\u02bc`\u00b4]"
RE_COMBINING = "[\u0300-\u036f]"
RE_URL = r"(?:https?://|www\.)\S+"
RE_STAR = r"\b(?:[1-5](?:\.[05])?\s*(?:/|out of)\s*5|(?:one|two|three|four|five|[1-5](?:\.[05])?)\+?[\s-]*stars?)\b"
RE_FREE = (r"in exchange for|influenster|voxbox|sponsored|#gifted"
           r"|(?:received|got|given|sent|provided)[^.!?]{0,60}(?:for free|free of charge|complimentary|free sample|in exchange|in a sample)"
           r"|(?:complimentary|free)\s+(?:sample|product|mini|set)")
# Gifts from friends or family ("got this as a gift") are deliberately NOT matched: they are not brand-provided products.
RE_EMOJI = "[\U0001F300-\U0001FAFF\u2600-\u27BF]"
ENTITIES = {"&nbsp;": " ", "&amp;": " and ", "&quot;": '"', "&lt;": " ", "&gt;": " ", "&#39;": "'"}


def normalize_text(s: pd.Series) -> pd.Series:
    """Vectorised normalisation; missing text stays missing."""
    s = s.str.replace(RE_HTML, " ", regex=True)
    for ent, rep in ENTITIES.items():
        s = s.str.replace(ent, rep, regex=False)
    s = s.str.normalize("NFKD").str.replace(RE_COMBINING, "", regex=True)       # crème -> creme
    s = s.str.replace(RE_QUOTE, "'", regex=True).str.lower()
    s = s.str.replace(RE_URL, " urltoken ", regex=True)
    s = s.str.replace(RE_STAR, " ", regex=True)
    s = (s.str.replace(r"\bcan't\b", "can not", regex=True).str.replace(r"\bcannot\b", "can not", regex=True)
          .str.replace(r"\bwon't\b", "will not", regex=True).str.replace(r"\bshan't\b", "shall not", regex=True)
          .str.replace(r"n't\b", " not", regex=True))
    s = s.str.replace(r"'(?:s|re|ve|ll|d|m)\b", "", regex=True).str.replace("'", "", regex=False)
    s = s.str.replace(r"[^a-z0-9\s]", " ", regex=True)
    s = s.str.replace(RE_STAR, " ", regex=True)          # second pass: punctuation removal can create new matches ("5+ stars" -> "5 stars")
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def build_stopwords():
    default = set(ENGLISH_STOP_WORDS)
    custom = default - set(PROTECTED)
    audit = pd.DataFrame([{"word": w, "category": c, "in_sklearn_default_list": w in default, "removed_from_stoplist": w in default} for w, c in PROTECTED.items()])
    return custom, audit


def remove_stopwords(norm: pd.Series, stop) -> pd.Series:
    pat = r"\b(?:" + "|".join(sorted((re.escape(w) for w in stop), key=len, reverse=True)) + r")\b"
    return norm.str.replace(pat, " ", regex=True).str.replace(r"\b[a-z]\b", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()


def run(ctx):
    df, n = ctx["df"], len(ctx["df"])
    S = {}
    raw = df.review_text
    has = df.has_text.to_numpy()
    stop, audit = build_stopwords()

    # Work in chunks of 100,000 reviews: the vectorised regex passes create several temporary copies of the text,
    # which would not fit in 3 GB of RAM if done on all 1.09 million reviews at once.
    prevalence = {"html_tags": RE_HTML, "html_entities": r"&(?:amp|quot|nbsp|lt|gt|#\d+);", "urls": RE_URL, "star_phrases": RE_STAR,
                  "n_t_contractions": "n['\u2019]t\\b", "curly_quotes": "[\u2018\u2019\u201c\u201d]", "emoji_or_symbols": RE_EMOJI,
                  "repeated_whitespace": r"\s{2,}", "free_product_disclosure": RE_FREE}
    counts = {k: 0 for k in prevalence}
    counts["uppercase_letters"] = 0
    out = {k: [] for k in ("norm", "title", "tokens", "star", "url", "free")}
    for start in range(0, n, 100_000):
        r = raw.iloc[start:start + 100_000]
        low = r.str.lower()
        for key, pat in prevalence.items():
            counts[key] += int(low.str.contains(pat, regex=True, na=False).sum())
        counts["uppercase_letters"] += int(r.str.contains(r"[A-Z]", regex=True, na=False).sum())
        out["star"].append(low.str.contains(RE_STAR, regex=True, na=False))
        out["url"].append(low.str.contains(RE_URL, regex=True, na=False))
        out["free"].append(low.str.contains(RE_FREE, regex=True, na=False))
        nm = normalize_text(r)
        out["norm"].append(nm)
        out["tokens"].append(remove_stopwords(nm, stop))
        out["title"].append(normalize_text(df.review_title.iloc[start:start + 100_000]))
        del low, nm
    S["rows_with_text"] = int(has.sum())
    for k, v in counts.items():
        S[f"raw_rows_with_{k}"] = v
    df["has_star_phrase"], df["has_url"], df["free_product_disclosure_flag"] = (pd.concat(out[k]) for k in ("star", "url", "free"))
    df["review_text_norm"], df["review_title_norm"], df["review_text_tokens"] = (pd.concat(out[k]) for k in ("norm", "title", "tokens"))
    del out
    low = raw.str.lower()
    df["n_tokens_norm"] = df.review_text_norm.str.count(r"\S+").astype("Int32")
    df["n_tokens_clean"] = df.review_text_tokens.str.count(r"\S+").astype("Int32")
    emptied = has & (df.review_text_norm.fillna("").str.len().to_numpy() == 0)
    S["rows_empty_after_normalisation"] = int(emptied.sum())          # non-Latin-only or link-only reviews
    S["stopword_list_default_size"], S["stopword_list_custom_size"] = len(ENGLISH_STOP_WORDS), len(stop)
    S["protected_words_removed_from_default_list"] = sorted(audit.loc[audit.removed_from_stoplist, "word"])
    S["mean_tokens_norm"] = round(float(df.n_tokens_norm.mean()), 2)
    S["mean_tokens_clean"] = round(float(df.n_tokens_clean.mean()), 2)
    S["stopword_reduction_pct"] = round(100 * (1 - df.n_tokens_clean.sum() / df.n_tokens_norm.sum()), 2)
    S["remaining_html_or_url_in_norm"] = int(df.review_text_norm.str.contains(r"<|>|://|www\.", regex=True, na=False).sum())
    S["remaining_star_phrases_in_norm"] = int(df.review_text_norm.str.contains(RE_STAR, regex=True, na=False).sum())
    log_op(ctx, "07", "Normalise review_text -> review_text_norm (HTML, URL token, accents, quotes, contractions, star phrases, case, punctuation)",
           int(has.sum()), n, n, "Original review_text preserved")
    log_op(ctx, "07", "Remove stop words with protected-term list -> review_text_tokens", int(has.sum()), n, n,
           f"default list {len(ENGLISH_STOP_WORDS)} words, custom {len(stop)}; {len(S['protected_words_removed_from_default_list'])} protected words kept")
    log_op(ctx, "07", "Flag star-rating phrases, URLs and free-product disclosures", int((df.has_star_phrase | df.has_url | df.free_product_disclosure_flag).sum()), n, n, "Flags only")

    # ---- evidence on a random sample: what the custom pipeline preserves vs the library default -----------------
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(np.flatnonzero(has), size=min(100_000, int(has.sum())), replace=False)
    samp = df.iloc[idx]
    neg = set(NEGATIONS)
    an_default = CountVectorizer(stop_words="english", lowercase=True).build_analyzer()       # scikit-learn defaults
    noise = {"didn", "doesn", "don", "isn", "wasn", "wouldn", "couldn", "shouldn", "haven", "hasn", "aren", "weren", "hadn", "won", "ve", "ll"}
    truth, kept_default, kept_custom, noise_default, noise_custom = 0, 0, 0, 0, 0
    for orig, norm, toks in zip(samp.review_text, samp.review_text_norm, samp.review_text_tokens):
        has_neg = bool(neg & set(norm.split()))
        t_def = set(an_default(orig.replace("\u2019", "'")))
        truth += has_neg
        kept_default += has_neg and bool(neg & t_def)
        kept_custom += has_neg and bool(neg & set(toks.split()))
        noise_default += bool(noise & t_def)
        noise_custom += bool(noise & set(toks.split()))
    S["sample_size"] = len(samp)
    S["sample_reviews_with_negation"] = int(truth)
    S["negation_retained_default_pipeline_pct"] = round(100 * kept_default / truth, 2)
    S["negation_retained_custom_pipeline_pct"] = round(100 * kept_custom / truth, 2)
    S["sample_reviews_with_contraction_fragment_tokens_default"] = int(noise_default)
    S["sample_reviews_with_contraction_fragment_tokens_custom"] = int(noise_custom)
    # document frequency (in the sample) of protected words that the library default would have deleted
    dfreq = {}
    sets = [set(t.split()) for t in samp.review_text_norm]
    for w in audit.loc[audit.removed_from_stoplist, "word"]:
        dfreq[w] = round(100 * sum(w in x for x in sets) / len(sets), 2)
    audit["pct_of_sampled_reviews_containing_word"] = audit.word.map(dfreq)
    audit.sort_values(["category", "pct_of_sampled_reviews_containing_word"], ascending=[True, False]).to_csv(config.TABLES_DIR / "w3_t12b_stopword_audit.csv", index=False)
    # words each library default would remove from skincare vocabulary, for the report
    S["skincare_words_in_default_stoplist"] = sorted(w for w in SKINCARE if w in ENGLISH_STOP_WORDS)

    # ---- before/after examples taken from the data ---------------------------------------------------------------
    cases = {"HTML tags/entities": low.str.contains(RE_HTML + r"|&(?:amp|nbsp|quot);", regex=True, na=False),
             "URL": df.has_url & (raw.str.len() < 260),
             "Star-rating phrase (label leakage)": df.has_star_phrase & (raw.str.len() < 200),
             "Negation contraction": raw.str.contains("(?i)\\b(?:didn|doesn|wasn|don|can)['\u2019]t\\b", regex=True, na=False) & (raw.str.len() < 160),
             "Free-product disclosure": df.free_product_disclosure_flag & (raw.str.len() < 200),
             "Accents / curly quotes": raw.str.contains("cr\u00e8me|caf\u00e9|\u00e9", regex=True, na=False) & (raw.str.len() < 180),
             "Skincare terms and 'thin'/'thick'": raw.str.contains(r"(?i)\b(?:thin|thick)\b", regex=True, na=False) & raw.str.contains(r"(?i)irritat|burn|sensitive", regex=True, na=False) & (raw.str.len() < 200),
             "Non-Latin script": df.non_latin_text_flag}
    ex = []
    for name, m in cases.items():
        pool = df.index[m.fillna(False).to_numpy()]
        if len(pool):
            i = int(np.random.default_rng(config.SEED).choice(pool))
            ex.append({"case": name, "row_id": int(df.at[i, "row_id"]), "original": df.at[i, "review_text"], "normalised": df.at[i, "review_text_norm"],
                       "tokens_after_stopword_removal": df.at[i, "review_text_tokens"]})
    pd.DataFrame(ex).to_csv(config.TABLES_DIR / "w3_t07_text_examples.csv", index=False)

    # ---- unit tests of the protection rules (re-run in step 09) -------------------------------------------------------
    tests = pd.Series(["It didn't work and it was NOT worth it", "No irritation, never burning!", "Can't use it, too thick and not hydrating",
                       "I gave it 2 stars. Visit www.example.com <br> Cr\u00e8me"])
    out = remove_stopwords(normalize_text(tests), stop)
    S["unit_test_outputs"] = out.tolist()
    ctx["stopwords"] = stop

    ctx["stats"]["text"] = S
    write_json(S, config.RESULTS_DIR / "07_text_preprocessing.json")
    ctx["log"].info("negation retained: default %.1f%% vs custom %.1f%% of %d sampled reviews with negation",
                    S["negation_retained_default_pipeline_pct"], S["negation_retained_custom_pipeline_pct"], S["sample_reviews_with_negation"])


if __name__ == "__main__":
    from common import run_standalone
    run_standalone(7)
