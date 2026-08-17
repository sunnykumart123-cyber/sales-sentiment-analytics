"""
run.py -- top-to-bottom pipeline: ETL -> SQL aggregations -> sentiment ML ->
evaluation/plots/exports. Run this once to regenerate everything the README,
DEFENSE_NOTES, and the Streamlit/Power BI dashboards depend on.

    python run.py
"""
import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd

import etl
import evaluate
import sentiment
import sql_report


def export_star_schema_csvs(db_path: str, out_dir: str) -> None:
    """Export the raw star-schema tables (not just the aggregated query results)
    as CSVs, for Power BI's Get Data > Text/CSV -- Power BI needs the underlying
    tables + relationships to build its own DAX measures and drill-throughs, not
    pre-aggregated numbers."""
    import sqlite3
    os.makedirs(out_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        for table in ["dim_date", "dim_product", "dim_customer", "dim_order", "fact_sales", "fact_reviews"]:
            pd.read_sql_query(f"SELECT * FROM {table}", conn).to_csv(
                os.path.join(out_dir, f"{table}.csv"), index=False
            )
    finally:
        conn.close()
    print(f"  star schema tables -> {out_dir}/ (for Power BI import)")


def run_pipeline(data_dir: str, db_path: str, queries_dir: str, exports_dir: str, plots_dir: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    os.makedirs(exports_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("\n" + "=" * 72)
    print("STEP 1/4 -- ETL: raw Olist CSVs -> SQLite star schema")
    print("=" * 72)
    etl.run_etl(data_dir, db_path)

    print("\n" + "=" * 72)
    print("STEP 2/4 -- SQL aggregations -> dashboard exports")
    print("=" * 72)
    sql_report.run_all_queries(db_path, queries_dir, exports_dir)
    export_star_schema_csvs(db_path, os.path.join(exports_dir, "star_schema"))

    print("\n" + "=" * 72)
    print("STEP 3/4 -- Sentiment ML pipeline (TF-IDF + Naive Bayes + Linear SVM)")
    print("=" * 72)
    df = sentiment.build_dataset(db_path)
    print(f"Reviews with text, ground-truth labeled: {len(df):,} "
          f"({(df['ground_truth'] == 'positive').mean():.1%} positive)")

    honest = sentiment.run_honest_pipeline(df)
    print(f"Naive Bayes  5-fold CV macro-F1: {honest['cv_stats']['Naive Bayes']['cv_f1_macro_mean']:.3f} "
          f"+/- {honest['cv_stats']['Naive Bayes']['cv_f1_macro_std']:.3f}")
    print(f"Linear SVM   5-fold CV macro-F1: {honest['cv_stats']['Linear SVM']['cv_f1_macro_mean']:.3f} "
          f"+/- {honest['cv_stats']['Linear SVM']['cv_f1_macro_std']:.3f}")

    circular_df = sentiment.build_circular_demo(df, honest)
    majority_pred = sentiment.majority_class_baseline(honest["y_test"])

    honest["predictions"].to_csv(os.path.join(exports_dir, "sentiment_test_predictions.csv"), index=False)

    print("\n" + "=" * 72)
    print("STEP 4/4 -- Evaluation: results table, plots, honesty/leakage check")
    print("=" * 72)
    results_table = evaluate.build_results_table(honest["y_test"], honest["predictions"], majority_pred)
    print("\nRESULTS TABLE (held-out test set, ground-truth labels)")
    print(results_table.to_string(index=False))
    results_table.to_csv(os.path.join(exports_dir, "sentiment_results_table.csv"), index=False)

    best_model_name = results_table.loc[results_table["model"].isin(evaluate.MODEL_COLUMN.keys())] \
        .sort_values("macro_f1", ascending=False).iloc[0]["model"]
    best_pipeline = honest["nb_pipeline"] if best_model_name == "Naive Bayes" else honest["svm_pipeline"]
    best_pred = honest["predictions"][evaluate.MODEL_COLUMN[best_model_name]]

    evaluate.plot_confusion_matrix(
        honest["y_test"], best_pred, best_model_name,
        os.path.join(plots_dir, "confusion_matrix_best_model.png"),
    )
    evaluate.plot_top_features(
        best_pipeline, best_model_name,
        os.path.join(plots_dir, "top_tfidf_features.png"),
    )
    evaluate.plot_sentiment_by_category(
        exports_dir, os.path.join(plots_dir, "sentiment_by_category.png"),
    )
    print(f"\nPlots saved to {plots_dir}/")

    tfidf_check = evaluate.demonstrate_tfidf_leakage(honest)
    imbalance_check = evaluate.demonstrate_imbalance_illusion(honest["y_test"], majority_pred)
    circular_check = evaluate.demonstrate_circular_labels(circular_df)
    report_text = evaluate.print_honesty_report(results_table, tfidf_check, imbalance_check, circular_check)

    with open(os.path.join(exports_dir, "honesty_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    with open(os.path.join(exports_dir, "honesty_report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "results_table": results_table.to_dict(orient="records"),
            "tfidf_leakage_check": tfidf_check,
            "imbalance_illusion_check": imbalance_check,
            "circular_label_check": circular_check,
            "cv_stats": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in honest["cv_stats"].items()},
        }, f, indent=2)

    print(f"\nAll exports written to {exports_dir}/, plots to {plots_dir}/")
    print("Run `streamlit run app.py` for the dashboard, or see dashboard_spec.md for Power BI.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full Sales & Sentiment Analytics pipeline")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--db-path", default="db/olist.db")
    parser.add_argument("--queries-dir", default="queries")
    parser.add_argument("--exports-dir", default="outputs/exports")
    parser.add_argument("--plots-dir", default="outputs/plots")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.data_dir, args.db_path, args.queries_dir, args.exports_dir, args.plots_dir)
