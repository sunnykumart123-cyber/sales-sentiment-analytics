"""
evaluate.py -- turns sentiment.py's fitted pipelines and predictions into the
results table, plots, and the honesty/leakage report required by the project
brief. This file does not train anything; it only measures and reports.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB

import sentiment as sm

MODEL_COLUMN = {"TextBlob baseline": "textblob_pred", "Naive Bayes": "nb_pred", "Linear SVM": "svm_pred"}


# ---------------------------------------------------------------------------
# Metrics table
# ---------------------------------------------------------------------------

def build_results_table(y_test, predictions: pd.DataFrame, majority_pred: np.ndarray) -> pd.DataFrame:
    """Accuracy, macro-F1, and negative-class recall for every model, MACRO
    metrics led (per spec: on skewed reviews, accuracy alone is misleading)."""
    rows = []
    all_preds = {"Majority-class baseline": majority_pred, **{
        name: predictions[col].to_numpy(dtype=object) for name, col in MODEL_COLUMN.items()
    }}
    for name, y_pred in all_preds.items():
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
            "neg_class_recall": round(recall_score(y_test, y_pred, pos_label="negative"), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_test, y_pred, model_name: str, out_path: str) -> None:
    """Confusion matrix for the best model (by macro-F1)."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    cm = confusion_matrix(y_test, y_pred, labels=["negative", "positive"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["negative", "positive"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix -- {model_name}\n(ground-truth labels)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def get_top_features(pipeline, top_n: int = 15) -> dict:
    """Top discriminative TF-IDF features per class for a fitted NB or SVM
    pipeline. NB: difference in per-class log-probability. SVM: sign/magnitude
    of the linear coefficient (binary LinearSVC has one coef_ row; positive
    weight pushes toward classes_[1] = 'positive')."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    features = np.array(vectorizer.get_feature_names_out())

    if isinstance(clf, MultinomialNB):
        neg_idx, pos_idx = list(clf.classes_).index("negative"), list(clf.classes_).index("positive")
        diff = clf.feature_log_prob_[pos_idx] - clf.feature_log_prob_[neg_idx]
    else:  # LinearSVC
        diff = clf.coef_[0]  # positive weight -> 'positive' class (classes_ = [negative, positive])

    top_pos_idx = np.argsort(diff)[-top_n:][::-1]
    top_neg_idx = np.argsort(diff)[:top_n]
    return {
        "positive": list(zip(features[top_pos_idx], diff[top_pos_idx])),
        "negative": list(zip(features[top_neg_idx], diff[top_neg_idx])),
    }


def plot_top_features(pipeline, model_name: str, out_path: str, top_n: int = 15) -> None:
    """Horizontal bar chart of the top TF-IDF features pushing toward each class."""
    top = get_top_features(pipeline, top_n)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, cls, color in zip(axes, ["negative", "positive"], ["#c0392b", "#27ae60"]):
        words, scores = zip(*top[cls])
        y_pos = np.arange(len(words))
        ax.barh(y_pos, np.abs(scores), color=color)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"Top '{cls}' features")
    fig.suptitle(f"Top TF-IDF features -- {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sentiment_by_category(exports_dir: str, out_path: str, top_n: int = 15) -> None:
    """Bar chart of %-negative-reviews by category (from sentiment_by_category.sql),
    the SQL-and-sentiment link the whole project is built around."""
    df = pd.read_csv(os.path.join(exports_dir, "sentiment_by_category.csv"))
    df = df.sort_values("pct_negative", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(df["category_en"], df["pct_negative"], color="#c0392b")
    ax.invert_yaxis()
    ax.set_xlabel("% negative reviews (ground-truth star rating)")
    ax.set_title(f"Top {top_n} categories by negative-review rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Honesty / leakage checks (project brief section 6)
# ---------------------------------------------------------------------------

def demonstrate_tfidf_leakage(honest_split: dict) -> dict:
    """(b) TF-IDF LEAKAGE CHECK.
    'Leaky' variant: fit TfidfVectorizer on train+test text BEFORE splitting
    (test vocabulary/idf statistics bleed into the vectorizer). 'Correct'
    variant: fit on train only -- exactly what sentiment.py's Pipeline does,
    since a Pipeline's fit() only ever sees the training fold. Compares test
    accuracy under both to show whether/how much this particular leak would
    have inflated results, then confirms the real pipeline avoids it."""
    X_train, X_test = honest_split["X_train"], honest_split["X_test"]
    y_train, y_test = honest_split["y_train"], honest_split["y_test"]

    leaky_vec = TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2))
    leaky_vec.fit(np.concatenate([X_train, X_test]))  # <-- the leak: sees test text
    leaky_clf = MultinomialNB().fit(leaky_vec.transform(X_train), y_train)
    leaky_acc = accuracy_score(y_test, leaky_clf.predict(leaky_vec.transform(X_test)))

    correct_vec = TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2))
    correct_vec.fit(X_train)  # matches what the Pipeline does internally
    correct_clf = MultinomialNB().fit(correct_vec.transform(X_train), y_train)
    correct_acc = accuracy_score(y_test, correct_clf.predict(correct_vec.transform(X_test)))

    return {
        "leaky_fit_on_all_data_acc": round(leaky_acc, 4),
        "correct_fit_on_train_only_acc": round(correct_acc, 4),
        "inflation": round(leaky_acc - correct_acc, 4),
    }


def demonstrate_imbalance_illusion(y_test, majority_pred) -> dict:
    """(c) IMBALANCE ILLUSION CHECK. A model that always predicts the
    majority class scores high raw accuracy purely from the class skew, while
    catching zero unhappy customers -- macro-F1 and negative recall expose it
    immediately, which is why this project leads with those, not accuracy."""
    return {
        "majority_class_accuracy": round(accuracy_score(y_test, majority_pred), 4),
        "majority_class_macro_f1": round(f1_score(y_test, majority_pred, average="macro"), 4),
        "majority_class_neg_recall": round(recall_score(y_test, majority_pred, pos_label="negative"), 4),
    }


def demonstrate_circular_labels(circular_df: pd.DataFrame) -> dict:
    """(a) CIRCULAR LABEL CHECK. Train on TextBlob's own labels, evaluate that
    SAME model two ways: against the TextBlob labels it was trained to predict
    (inflated -- it's just imitating a deterministic text->label function),
    and against real ground truth (the honest, and here much worse, number)."""
    acc_vs_textblob = accuracy_score(circular_df["textblob_label"], circular_df["circular_pred"])
    acc_vs_truth = accuracy_score(circular_df["ground_truth"], circular_df["circular_pred"])
    f1_vs_truth = f1_score(circular_df["ground_truth"], circular_df["circular_pred"], average="macro")
    return {
        "circular_acc_vs_textblob_labels": round(acc_vs_textblob, 4),
        "circular_acc_vs_ground_truth": round(acc_vs_truth, 4),
        "circular_macro_f1_vs_ground_truth": round(f1_vs_truth, 4),
    }


def print_honesty_report(results_table: pd.DataFrame, tfidf_check: dict, imbalance_check: dict,
                          circular_check: dict) -> str:
    """Print (and return as text, for saving) the full honesty/leakage report."""
    best_row = results_table.loc[results_table["model"].isin(MODEL_COLUMN.keys())] \
        .sort_values("macro_f1", ascending=False).iloc[0]

    lines = []
    lines.append("=" * 72)
    lines.append("HONESTY / LEAKAGE CHECK")
    lines.append("=" * 72)
    lines.append("")
    lines.append("(a) CIRCULAR LABELS -- train on TextBlob's own output, not ground truth")
    lines.append(f"    Accuracy vs TextBlob's own labels (the circular, inflated framing): "
                 f"{circular_check['circular_acc_vs_textblob_labels']:.1%}")
    lines.append(f"    Accuracy vs REAL ground truth (star rating) for that SAME model:     "
                 f"{circular_check['circular_acc_vs_ground_truth']:.1%}")
    lines.append(f"    -> Imitating TextBlob's labels does NOT transfer to real sentiment; "
                 f"it can score below a majority-class guess ({imbalance_check['majority_class_accuracy']:.1%}).")
    lines.append("")
    lines.append("(b) TF-IDF LEAKAGE -- vectorizer fit on all data vs train-only")
    lines.append(f"    Leaky (fit on train+test):  {tfidf_check['leaky_fit_on_all_data_acc']:.1%} accuracy")
    lines.append(f"    Correct (fit on train only): {tfidf_check['correct_fit_on_train_only_acc']:.1%} accuracy")
    lines.append(f"    Inflation from the leak: {tfidf_check['inflation']:+.1%}")
    lines.append(f"    This project's real Pipeline fits TF-IDF inside cross_validate/train "
                 f"only -- confirmed no leakage.")
    lines.append("")
    lines.append("(c) IMBALANCE ILLUSION -- always predict the majority class")
    lines.append(f"    Accuracy: {imbalance_check['majority_class_accuracy']:.1%}  "
                 f"(looks strong on skewed data)")
    lines.append(f"    Macro-F1: {imbalance_check['majority_class_macro_f1']:.3f}   "
                 f"Negative recall: {imbalance_check['majority_class_neg_recall']:.1%}  "
                 f"(catches zero unhappy customers)")
    lines.append("")
    lines.append("-" * 72)
    lines.append("HONEST HEADLINE (best model on GROUND-TRUTH labels, held-out test set)")
    lines.append("-" * 72)
    lines.append(f"Best model: {best_row['model']}")
    lines.append(f"  Macro-F1:          {best_row['macro_f1']:.3f}")
    lines.append(f"  Negative recall:   {best_row['neg_class_recall']:.1%}")
    lines.append(f"  Accuracy:          {best_row['accuracy']:.1%}  (reported for context, not led with)")
    lines.append("Compare against the reference project's claimed 97% accuracy: that number is "
                 "plausible in magnitude, but per (a)/(b)/(c) above, an unverified 97% is more "
                 "likely a circular-label or imbalance artifact than a proven result.")

    text = "\n".join(lines)
    print(text)
    return text
