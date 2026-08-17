"""
etl.py -- load raw Olist CSVs into a tidy SQLite star schema.

Source: "Brazilian E-Commerce Public Dataset by Olist" (~99k orders,
2016-09..2018-10). Raw files are order-item grain (order_items), order grain
(orders, payments), product grain (products), customer grain (customers),
and review grain (order_reviews). ETL here: parse dates, dedupe, drop
orders/items with missing keys, translate category names, and write a small
star schema (dim_date, dim_product, dim_customer, dim_order, fact_sales,
fact_reviews) that queries/*.sql and sentiment.py both read from.

KNOWN DATA LIMITATION (documented, not hidden -- see README "Honesty" section):
Olist does not publish an original list price, a promo/discount flag, or
product cost (COGS). So "discount" and "margin" in this project are PROXIES:
  - discount_pct: how far a sale's price sits below that same product's own
    highest observed selling price in the dataset (a stand-in "list price").
  - margin: not computable without COGS, so downstream analysis reports
    revenue and average selling price impact, not true gross margin.
"""
import argparse
import os
import sqlite3

import pandas as pd


def load_csv(data_dir: str, name: str, **kwargs) -> pd.DataFrame:
    """Read one raw Olist CSV by base filename."""
    path = os.path.join(data_dir, f"olist_{name}_dataset.csv")
    return pd.read_csv(path, **kwargs)


def build_dim_date(purchase_dates: pd.Series) -> pd.DataFrame:
    """One row per calendar date present in the order data (date dimension)."""
    dates = pd.to_datetime(purchase_dates.dropna().dt.date.unique())
    dim = pd.DataFrame({"date": dates})
    dim["date_key"] = dim["date"].dt.strftime("%Y%m%d").astype(int)
    dim["year"] = dim["date"].dt.year
    dim["month"] = dim["date"].dt.month
    dim["month_name"] = dim["date"].dt.strftime("%b")
    dim["quarter"] = dim["date"].dt.quarter
    dim["day_of_week"] = dim["date"].dt.day_name()
    dim["date"] = dim["date"].dt.strftime("%Y-%m-%d")
    return dim[["date_key", "date", "year", "month", "month_name", "quarter", "day_of_week"]]


def build_dim_product(data_dir: str) -> pd.DataFrame:
    """Product dimension with English category names (left join, fallback to Portuguese)."""
    products = load_csv(data_dir, "products")
    translation = pd.read_csv(os.path.join(data_dir, "product_category_name_translation.csv"))

    products = products.drop_duplicates(subset="product_id")
    dim = products.merge(translation, on="product_category_name", how="left")
    dim["category_en"] = dim["product_category_name_english"].fillna(
        dim["product_category_name"]
    ).fillna("unknown")
    dim = dim.rename(columns={"product_category_name": "category_pt"})
    dim["category_pt"] = dim["category_pt"].fillna("unknown")
    return dim[[
        "product_id", "category_pt", "category_en",
        "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
    ]]


def build_dim_customer(data_dir: str) -> pd.DataFrame:
    """Customer dimension keyed on customer_unique_id (the real repeat-buyer key --
    Olist mints a fresh customer_id per order, so customer_unique_id is what lets us
    measure repeat purchases)."""
    customers = load_csv(data_dir, "customers")
    dim = customers.drop_duplicates(subset="customer_unique_id")[
        ["customer_unique_id", "customer_city", "customer_state"]
    ].rename(columns={"customer_city": "city", "customer_state": "state"})
    return dim


def build_dim_order(data_dir: str, customers: pd.DataFrame, dim_date: pd.DataFrame) -> pd.DataFrame:
    """Order-level bridge table: status, dates, delivery lag, and aggregated payment
    info (installments/type), so fact_sales (item grain) doesn't repeat order-level
    columns on every line item."""
    orders = load_csv(
        data_dir, "orders",
        parse_dates=["order_purchase_timestamp", "order_approved_at",
                     "order_delivered_carrier_date", "order_delivered_customer_date",
                     "order_estimated_delivery_date"],
    ).drop_duplicates(subset="order_id")

    orders = orders.merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left"
    )

    orders["date_key"] = orders["order_purchase_timestamp"].dt.strftime("%Y%m%d")
    orders["date_key"] = pd.to_numeric(orders["date_key"], errors="coerce").astype("Int64")
    orders["delivery_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.days

    payments = load_csv(data_dir, "order_payments")
    pay_agg = payments.groupby("order_id").agg(
        total_payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
    ).reset_index()
    pay_type = (
        payments.sort_values("payment_value", ascending=False)
        .drop_duplicates(subset="order_id")[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )
    pay = pay_agg.merge(pay_type, on="order_id", how="left")

    dim = orders.merge(pay, on="order_id", how="left")
    return dim[[
        "order_id", "customer_unique_id", "order_status", "date_key", "delivery_days",
        "total_payment_value", "max_installments", "primary_payment_type",
    ]]


def build_fact_sales(data_dir: str) -> pd.DataFrame:
    """Order-item grain fact table with the discount_pct proxy.

    discount_pct for a line item = (product_max_price - price) / product_max_price,
    where product_max_price is that same product_id's highest observed price across
    all its transactions in this dataset (proxy "list price" -- see module docstring).
    A product sold only once has discount_pct = 0 by construction (no lower price to
    compare against), which is the correct behavior for a "how far below this
    product's own ceiling" metric.
    """
    items = load_csv(data_dir, "order_items", parse_dates=["shipping_limit_date"])
    items = items.drop_duplicates(subset=["order_id", "order_item_id"])
    items = items.dropna(subset=["order_id", "product_id", "price"])

    max_price = items.groupby("product_id")["price"].transform("max")
    items["discount_pct"] = ((max_price - items["price"]) / max_price).clip(lower=0).fillna(0)

    return items[[
        "order_id", "order_item_id", "product_id", "seller_id",
        "price", "freight_value", "discount_pct",
    ]]


def build_fact_reviews(data_dir: str) -> pd.DataFrame:
    """Review-grain fact table. Kept at raw grain (one row per review); sentiment.py
    derives ground-truth labels from review_score at model-build time rather than
    baking a label into the warehouse, so the labeling rule stays visible/auditable."""
    reviews = load_csv(
        data_dir, "order_reviews",
        parse_dates=["review_creation_date", "review_answer_timestamp"],
        encoding="utf-8",
    )
    reviews = reviews.sort_values("review_answer_timestamp").drop_duplicates(
        subset="review_id", keep="last"
    )
    reviews["review_comment_message"] = reviews["review_comment_message"].fillna("")
    reviews["date_key"] = reviews["review_creation_date"].dt.strftime("%Y%m%d")
    reviews["date_key"] = pd.to_numeric(reviews["date_key"], errors="coerce").astype("Int64")
    return reviews[[
        "review_id", "order_id", "review_score", "review_comment_message", "date_key",
    ]]


def write_tables(db_path: str, tables: dict) -> None:
    """Write each dataframe to SQLite, replacing any existing table of the same name."""
    conn = sqlite3.connect(db_path)
    try:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_pk ON {name} ({df.columns[0]})")
        conn.commit()
    finally:
        conn.close()


def run_etl(data_dir: str, db_path: str) -> None:
    """Top-level ETL entry point: raw CSVs -> star schema -> SQLite file."""
    customers_raw = load_csv(data_dir, "customers")

    dim_product = build_dim_product(data_dir)
    dim_customer = build_dim_customer(data_dir)

    orders_for_dates = load_csv(data_dir, "orders", parse_dates=["order_purchase_timestamp"])
    dim_date = build_dim_date(orders_for_dates["order_purchase_timestamp"])

    dim_order = build_dim_order(data_dir, customers_raw, dim_date)
    fact_sales = build_fact_sales(data_dir)
    fact_reviews = build_fact_reviews(data_dir)

    write_tables(db_path, {
        "dim_date": dim_date,
        "dim_product": dim_product,
        "dim_customer": dim_customer,
        "dim_order": dim_order,
        "fact_sales": fact_sales,
        "fact_reviews": fact_reviews,
    })

    print(f"ETL complete -> {db_path}")
    for name, df in [
        ("dim_date", dim_date), ("dim_product", dim_product), ("dim_customer", dim_customer),
        ("dim_order", dim_order), ("fact_sales", fact_sales), ("fact_reviews", fact_reviews),
    ]:
        print(f"  {name}: {len(df):,} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load raw Olist CSVs into a SQLite star schema")
    parser.add_argument("--data-dir", default="data", help="folder with olist_*.csv files")
    parser.add_argument("--db-path", default="db/olist.db", help="output SQLite file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(os.path.dirname(args.db_path), exist_ok=True)
    run_etl(args.data_dir, args.db_path)
