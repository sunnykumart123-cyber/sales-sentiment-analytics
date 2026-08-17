"""
sentiment.py -- text cleaning, TF-IDF + Naive Bayes / Linear SVM, TextBlob
lexicon baseline, and the circular-label demonstration used by evaluate.py's
honesty check.

LABEL SOURCE (the whole validity of this pipeline hinges on this choice --
see README "Honesty / leakage check"):
  - ground_truth label = review_score mapped to pos/neg (4-5 -> positive,
    1-2 -> negative, 3 dropped as neutral). This is what NB/SVM are trained
    to predict, and what every headline metric is evaluated against.
  - TextBlob's own polarity->label call is used ONLY as a separate lexicon
    baseline, scored against ground_truth. It is never used as a training
    target for the honest models -- see build_circular_demo_predictions()
    for why training on it inflates apparent accuracy without measuring
    real sentiment.

LANGUAGE CAVEAT (documented, not hidden): Olist reviews are in Portuguese.
TextBlob's polarity lexicon is English-only, so most Portuguese text scores
0.0 polarity (no vocabulary match) -- the baseline is expected to perform
poorly, and that mismatch is itself part of the honest comparison: TF-IDF +
NB/SVM are language-agnostic (they learn from whatever tokens are in THIS
corpus), which is a real, defensible reason ML beats an off-the-shelf
English lexicon here.
"""
import re
import sqlite3

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from textblob import TextBlob

RANDOM_SEED = 42
URL_RE = re.compile(r"http\S+|www\.\S+")
PUNCT_RE = re.compile(r"[^a-zà-ÿ0-9\s]")


def load_reviews(db_path: str) -> pd.DataFrame:
    """Pull review_score + review_comment_message for reviews that have text."""
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT review_id, review_score, review_comment_message "
            "FROM fact_reviews WHERE TRIM(review_comment_message) != ''",
            conn,
        )
    finally:
        conn.close()
    return df


def clean_text(text: str) -> str:
    """Lowercase, strip URLs and punctuation. Kept deliberately light-touch --
    no stemming/stopword removal, since TF-IDF's own idf weighting already
    downweights near-universal tokens, and Portuguese stopword lists add
    complexity this KISS pipeline doesn't need."""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def label_from_star_rating(score: int) -> str:
    """Ground-truth sentiment label from the review's star rating.
    4-5 stars -> positive, 1-2 stars -> negative, 3 stars -> neutral (dropped
    by the caller, not a training/eval target -- ambiguous middle ground)."""
    if score >= 4:
        return "positive"
    if score <= 2:
        return "negative"
    return "neutral"


def textblob_predict(text: str) -> str:
    """Lexicon baseline: TextBlob polarity -> label. polarity > 0 required for
    'positive' (not >= 0) because most Portuguese text scores exactly 0.0
    (no English-lexicon match) -- treating that as positive would silently
    call every unmatched review positive, which is not a real prediction."""
    polarity = TextBlob(text).sentiment.polarity
    return "positive" if polarity > 0 else "negative"


def build_dataset(db_path: str) -> pd.DataFrame:
    """Load reviews, clean text, attach ground-truth + TextBlob labels, and
    drop the neutral (3-star) bucket so this stays a clean binary task."""
    raw = load_reviews(db_path)
    raw["clean_text"] = raw["review_comment_message"].map(clean_text)
    raw = raw[raw["clean_text"].str.len() > 0]

    raw["ground_truth"] = raw["review_score"].map(label_from_star_rating)
    raw = raw[raw["ground_truth"] != "neutral"].reset_index(drop=True)

    raw["textblob_label"] = raw["clean_text"].map(textblob_predict)
    return raw


def build_nb_pipeline() -> ImbPipeline:
    """TF-IDF -> random oversampling (train folds only, via imblearn Pipeline)
    -> Multinomial Naive Bayes. Oversampling (not class_weight) is used here
    because MultinomialNB has no native class_weight parameter."""
    return ImbPipeline([
        ("tfidf", TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2))),
        ("oversample", RandomOverSampler(random_state=RANDOM_SEED)),
        ("clf", MultinomialNB()),
    ])


def build_svm_pipeline() -> Pipeline:
    """TF-IDF -> Linear SVM with class_weight='balanced' (the other imbalance
    strategy named in the spec -- weighting the loss instead of resampling)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2))),
        ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_SEED, max_iter=5000)),
    ])


def cross_validate_pipeline(pipeline, X_train, y_train, n_splits: int = 5) -> dict:
    """5-fold CV on the TRAINING split only, to sanity-check that macro-F1 is
    stable and that the imbalance handling isn't just a lucky single split.
    The vectorizer and resampler are refit inside every fold (they're pipeline
    steps), so no test-fold vocabulary or synthetic samples leak across folds."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv,
        scoring=["accuracy", "f1_macro"], n_jobs=-1,
    )
    return {
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "cv_accuracy_std": scores["test_accuracy"].std(),
        "cv_f1_macro_mean": scores["test_f1_macro"].mean(),
        "cv_f1_macro_std": scores["test_f1_macro"].std(),
    }


def run_honest_pipeline(df: pd.DataFrame, test_size: float = 0.2):
    """Split on ground_truth labels (stratified), fit NB + SVM to PREDICT
    ground_truth, and return everything evaluate.py needs: the split itself,
    fitted pipelines, CV stats, and test-set predictions."""
    # pandas' default Arrow-backed string dtype (pandas >= 3.0) isn't handled
    # by sklearn's fancy indexing -- force plain numpy object arrays.
    X = df["clean_text"].to_numpy(dtype=object)
    y = df["ground_truth"].to_numpy(dtype=object)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(df)),
        test_size=test_size, stratify=y, random_state=RANDOM_SEED,
    )

    nb = build_nb_pipeline()
    svm = build_svm_pipeline()

    cv_stats = {
        "Naive Bayes": cross_validate_pipeline(nb, X_train, y_train),
        "Linear SVM": cross_validate_pipeline(svm, X_train, y_train),
    }

    nb.fit(X_train, y_train)
    svm.fit(X_train, y_train)

    predictions = pd.DataFrame({
        "review_id": df.loc[idx_test, "review_id"].values,
        "text": X_test,
        "true_label": y_test,
        "textblob_pred": [textblob_predict(t) for t in X_test],
        "nb_pred": nb.predict(X_test),
        "svm_pred": svm.predict(X_test),
    })

    return {
        "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
        "nb_pipeline": nb, "svm_pipeline": svm,
        "cv_stats": cv_stats, "predictions": predictions,
    }


def build_circular_demo(df: pd.DataFrame, honest_split: dict) -> pd.DataFrame:
    """The trap, reproduced on purpose: train the SAME NB pipeline to predict
    TextBlob's own labels instead of ground_truth, using the IDENTICAL
    train/test rows as the honest run (so this is a fair, like-for-like
    comparison, not a different sample size or split).

    Predicting TextBlob's label is an easy learning problem -- it's a
    deterministic function of the text (mostly keyword polarity), so a model
    with enough vocabulary features can approximate that function closely.
    High accuracy against TextBlob's own labels therefore shows "the model
    learned to imitate TextBlob", not "the model learned customer sentiment".
    Evaluating that same circular model against ground_truth exposes the gap.
    """
    # re-derive the same row alignment used in run_honest_pipeline via review_id
    test_ids = set(honest_split["predictions"]["review_id"])
    is_test = df["review_id"].isin(test_ids)

    X_train = df.loc[~is_test, "clean_text"].to_numpy(dtype=object)
    X_test = df.loc[is_test, "clean_text"].to_numpy(dtype=object)
    textblob_train = df.loc[~is_test, "textblob_label"].to_numpy(dtype=object)
    textblob_test = df.loc[is_test, "textblob_label"].to_numpy(dtype=object)
    truth_test = df.loc[is_test, "ground_truth"].to_numpy(dtype=object)

    circular_nb = build_nb_pipeline()
    circular_nb.fit(X_train, textblob_train)
    circular_pred = circular_nb.predict(X_test)

    return pd.DataFrame({
        "textblob_label": textblob_test,
        "circular_pred": circular_pred,
        "ground_truth": truth_test,
    })


def majority_class_baseline(y_test) -> np.ndarray:
    """'Always predict the majority class' baseline -- the imbalance-illusion
    check. With ~71% positive reviews (among reviews that have text) this
    scores deceptively high accuracy while never catching a single unhappy
    customer (0% negative recall)."""
    majority = pd.Series(y_test).mode()[0]
    return np.full(len(y_test), majority)
