"""
app.py -- Streamlit fallback dashboard (runs the project without Power BI).

Reads the tables sql_report.py exported to outputs/exports/ and the
sentiment results evaluate.py produced. Same filters (date, category,
product) as the Power BI build in dashboard_spec.md.

    streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st

# Resolve relative to this file, not the process's cwd -- Streamlit can be
# launched from a different working directory (e.g. a repo root one level up).
APP_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORTS_DIR = os.path.join(APP_DIR, "outputs", "exports")

st.set_page_config(page_title="Sales & Sentiment Analytics", layout="wide")


@st.cache_data
def load_exports() -> dict:
    """Load every export CSV once per session; cheap filters happen after this."""
    names = [
        "revenue_by_category_month", "discount_effect", "product_performance",
        "customer_metrics", "sentiment_by_category", "sentiment_results_table",
    ]
    return {name: pd.read_csv(os.path.join(EXPORTS_DIR, f"{name}.csv")) for name in names}


@st.cache_data
def load_honesty_report() -> str:
    path = os.path.join(EXPORTS_DIR, "honesty_report.txt")
    if not os.path.exists(path):
        return "Run `python run.py` first to generate the honesty/leakage report."
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


data = load_exports()

if data["revenue_by_category_month"].empty:
    st.warning("No data found. Run `python run.py` first to build the exports.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
rev = data["revenue_by_category_month"]
all_categories = sorted(rev["category_en"].dropna().unique())
all_months = sorted(rev[["year", "month", "month_name"]].drop_duplicates().itertuples(index=False))

with st.sidebar:
    st.subheader("Filters")
    selected_categories = st.multiselect("Category", all_categories, default=[])
    month_labels = [f"{y}-{m:02d} ({name})" for y, m, name in all_months]
    month_range = st.select_slider(
        "Month range", options=month_labels,
        value=(month_labels[0], month_labels[-1]) if month_labels else (None, None),
    )

categories_filter = selected_categories if selected_categories else all_categories
start_idx = month_labels.index(month_range[0]) if month_labels else 0
end_idx = month_labels.index(month_range[1]) if month_labels else 0
active_months = set(all_months[start_idx:end_idx + 1])

rev_f = rev[
    rev["category_en"].isin(categories_filter)
    & rev[["year", "month", "month_name"]].apply(tuple, axis=1).isin(active_months)
]
discount_f = data["discount_effect"][data["discount_effect"]["category_en"].isin(categories_filter)]
products_f = data["product_performance"][data["product_performance"]["category_en"].isin(categories_filter)]
sentiment_cat_f = data["sentiment_by_category"][data["sentiment_by_category"]["category_en"].isin(categories_filter)]

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
st.title("Sales & Sentiment Analytics")

cm = data["customer_metrics"].set_index("metric")["value"]
total_revenue = rev_f["revenue"].sum()
total_negative_reviews = sentiment_cat_f["negative_reviews"].sum()
total_reviews_in_scope = sentiment_cat_f["reviews"].sum()
pct_negative = (total_negative_reviews / total_reviews_in_scope * 100) if total_reviews_in_scope else 0

with st.container(horizontal=True):
    st.metric("Revenue (filtered)", f"R$ {total_revenue:,.0f}", border=True)
    st.metric("Average order value", f"R$ {cm['average_order_value']:.2f}", border=True)
    st.metric("Repeat purchase rate", f"{cm['repeat_purchase_rate_pct']:.1f}%", border=True)
    st.metric("Negative reviews (filtered)", f"{pct_negative:.1f}%", border=True,
               help="Share of reviews with a 1-2 star rating, in the selected categories")

# ---------------------------------------------------------------------------
# Sales charts
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Revenue by category")
        by_cat = rev_f.groupby("category_en")["revenue"].sum().sort_values(ascending=False).head(15)
        st.bar_chart(by_cat)

with col2:
    with st.container(border=True):
        st.subheader("Discount depth vs. units sold")
        st.caption("discount_pct is a proxy: how far a sale sits below that product's own highest "
                   "observed price (Olist publishes no list price or promo flag) -- see README.")
        band_order = ["0% (full price)", "1-10%", "10-25%", "25-50%", "50%+"]
        by_band = discount_f.groupby("discount_band")["units_sold"].sum().reindex(band_order)
        st.bar_chart(by_band)

# ---------------------------------------------------------------------------
# Product performance + sentiment by category
# ---------------------------------------------------------------------------
col3, col4 = st.columns(2)
with col3:
    with st.container(border=True):
        st.subheader("Top products by revenue")
        top_products = products_f.sort_values("revenue", ascending=False).head(10)
        st.dataframe(
            top_products[["product_id", "category_en", "units_sold", "revenue", "avg_review_score"]],
            hide_index=True,
        )
        st.subheader("Bottom products by revenue (min. 5 units sold)")
        bottom_products = products_f.sort_values("revenue", ascending=True).head(10)
        st.dataframe(
            bottom_products[["product_id", "category_en", "units_sold", "revenue", "avg_review_score"]],
            hide_index=True,
        )

with col4:
    with st.container(border=True):
        st.subheader("% negative reviews by category")
        top_negative = sentiment_cat_f.sort_values("pct_negative", ascending=False).head(15)
        st.bar_chart(top_negative.set_index("category_en")["pct_negative"])

# ---------------------------------------------------------------------------
# Product drill-through: sells well but disappoints / delights but under-sells
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Product drill-through -- sales vs. sentiment")
    st.caption("Flags products that sell well but have low review scores (churn risk) or score "
               "well but barely sell (marketing opportunity).")

    scored = products_f.dropna(subset=["avg_review_score"]).copy()
    if not scored.empty:
        revenue_p60 = scored["revenue"].quantile(0.6)
        review_p40 = scored["avg_review_score"].quantile(0.4)
        review_p60 = scored["avg_review_score"].quantile(0.6)

        churn_risk = scored[(scored["revenue"] >= revenue_p60) & (scored["avg_review_score"] <= review_p40)]
        marketing_opportunity = scored[(scored["revenue"] < revenue_p60) & (scored["avg_review_score"] >= review_p60)]

        tab1, tab2 = st.tabs(["Sells well, disappoints (churn risk)", "Delights, under-sells (opportunity)"])
        with tab1:
            st.dataframe(
                churn_risk.sort_values("revenue", ascending=False)
                [["product_id", "category_en", "revenue", "units_sold", "avg_review_score"]],
                hide_index=True,
            )
        with tab2:
            st.dataframe(
                marketing_opportunity.sort_values("avg_review_score", ascending=False)
                [["product_id", "category_en", "revenue", "units_sold", "avg_review_score"]],
                hide_index=True,
            )

# ---------------------------------------------------------------------------
# Sentiment model results + honesty report
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Sentiment model results (held-out test set)")
    st.dataframe(data["sentiment_results_table"], hide_index=True)

with st.expander("Honesty / leakage check"):
    st.text(load_honesty_report())
