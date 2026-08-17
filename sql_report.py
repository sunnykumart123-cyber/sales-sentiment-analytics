"""
sql_report.py -- run the queries/*.sql aggregations against the SQLite star
schema built by etl.py, and export each result to CSV + Parquet for the
dashboard (Streamlit app.py and the Power BI build in dashboard_spec.md both
read these exports directly).
"""
import argparse
import glob
import os
import sqlite3

import pandas as pd


def run_query_file(conn: sqlite3.Connection, sql_path: str) -> pd.DataFrame:
    """Execute one .sql file (a single SELECT statement) and return the result."""
    with open(sql_path, "r", encoding="utf-8") as f:
        sql = f.read()
    return pd.read_sql_query(sql, conn)


def export_table(df: pd.DataFrame, name: str, exports_dir: str) -> None:
    """Write a query result to both CSV (human-readable) and Parquet (dashboard-fast)."""
    csv_path = os.path.join(exports_dir, f"{name}.csv")
    parquet_path = os.path.join(exports_dir, f"{name}.parquet")
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)


def run_all_queries(db_path: str, queries_dir: str, exports_dir: str) -> dict:
    """Run every .sql file in queries_dir, export results, return {name: dataframe}."""
    os.makedirs(exports_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    results = {}
    try:
        for sql_path in sorted(glob.glob(os.path.join(queries_dir, "*.sql"))):
            name = os.path.splitext(os.path.basename(sql_path))[0]
            df = run_query_file(conn, sql_path)
            export_table(df, name, exports_dir)
            results[name] = df
            print(f"  {name}: {len(df):,} rows -> {exports_dir}/{name}.csv")
    finally:
        conn.close()
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SQL aggregations and export dashboard tables")
    parser.add_argument("--db-path", default="db/olist.db")
    parser.add_argument("--queries-dir", default="queries")
    parser.add_argument("--exports-dir", default="outputs/exports")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Running SQL aggregations...")
    run_all_queries(args.db_path, args.queries_dir, args.exports_dir)
    print("Done.")
