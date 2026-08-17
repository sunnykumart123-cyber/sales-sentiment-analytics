# Power BI build spec

Primary deliverable for the "BI dashboard" pillar of this project. Power BI itself
is a GUI, so this document is the build guide; `app.py` (Streamlit) is the
fallback that runs the same views without Power BI installed.

Run `python run.py` first -- it populates `outputs/exports/star_schema/*.csv`
(the raw dimension/fact tables, for building real relationships and DAX) and
`outputs/exports/*.csv` (the pre-aggregated query results, useful as a sanity
check against your DAX measures).

## 1. Data sources

Get Data > Text/CSV, import each of these from `outputs/exports/star_schema/`:

| File | Role |
|---|---|
| `dim_date.csv` | Date dimension |
| `dim_product.csv` | Product dimension (category_en, dimensions, weight) |
| `dim_customer.csv` | Customer dimension (customer_unique_id, city, state) |
| `dim_order.csv` | Order-level bridge (status, delivery, payment) |
| `fact_sales.csv` | Order-item grain fact (price, freight, discount_pct) |
| `fact_reviews.csv` | Review grain fact (review_score, review text, date_key) |

Also import `outputs/exports/sentiment_results_table.csv` (model accuracy/macro-F1/
neg-recall) as a small standalone table for an optional "model validity" card --
it has no relationship to the star schema, it's reference data only.

## 2. Data model (relationships)

Build a standard star schema in Model view:

```
dim_date (date_key) ---------------- 1:*  dim_order (date_key)
dim_customer (customer_unique_id) -- 1:*  dim_order (customer_unique_id)
dim_order (order_id) --------------- 1:*  fact_sales (order_id)
dim_order (order_id) --------------- 1:*  fact_reviews (order_id)
dim_product (product_id) ----------- 1:*  fact_sales (product_id)
```

Set every relationship to **Single** cross-filter direction, dim -> fact,
**except** `dim_order -> fact_reviews`, which needs **Both** so a review-score
slicer can filter `fact_sales` through `dim_order` (needed for the sentiment
gauge to respond to product/category slicers). Mark `dim_date[date]` as the
model's **Date table** (Table tools > Mark as date table) so time-intelligence
DAX (`SAMEPERIODLASTYEAR`, etc.) works if you extend this later.

**Known limitation to model around (state it on the page, don't hide it):**
`fact_reviews` is at the *order* grain, not the *line-item* grain -- an order
with several different products shares one review score across all of them.
Any product-level sentiment measure here is therefore a smoothed estimate for
multi-item orders. This is a source-data limitation (Olist doesn't record
per-item reviews), not a modeling choice.

## 3. DAX measures

Create these in a dedicated "Measures" table (New Table > blank, then add
measures to it -- keeps them out of the fact tables in the field list).

```dax
Total Revenue = SUM(fact_sales[price])

Total Orders = DISTINCTCOUNT(fact_sales[order_id])

Average Order Value =
DIVIDE([Total Revenue] + SUM(fact_sales[freight_value]), [Total Orders])

Avg Discount % = AVERAGE(fact_sales[discount_pct])

-- Ground-truth sentiment label, computed in DAX from review_score (mirrors
-- sentiment.py's label_from_star_rating -- keep these two in sync if you
-- change the rule in one place).
Review Sentiment =
VAR Score = fact_reviews[review_score]
RETURN
    SWITCH(
        TRUE(),
        Score >= 4, "positive",
        Score <= 2, "negative",
        "neutral"
    )

Total Reviews (rated) =
CALCULATE(
    COUNTROWS(fact_reviews),
    fact_reviews[review_score] <> BLANK()
)

Negative Reviews =
CALCULATE(
    COUNTROWS(fact_reviews),
    fact_reviews[review_score] <= 2
)

Pct Negative Reviews = DIVIDE([Negative Reviews], [Total Reviews (rated)])

Avg Review Score = AVERAGE(fact_reviews[review_score])

Repeat Purchase Rate =
VAR CustomersWithOrders =
    SUMMARIZE(dim_order, dim_customer[customer_unique_id],
        "OrderCount", CALCULATE(DISTINCTCOUNT(dim_order[order_id])))
VAR RepeatCustomers =
    COUNTROWS(FILTER(CustomersWithOrders, [OrderCount] > 1))
RETURN DIVIDE(RepeatCustomers, COUNTROWS(CustomersWithOrders))
```

## 4. Pages & visuals

**Page 1 -- Sales overview**
- KPI cards (top row): Total Revenue, Average Order Value, Total Orders,
  Repeat Purchase Rate.
- Clustered bar chart: `dim_product[category_en]` (axis) x `[Total Revenue]`
  (value) -- revenue by category.
- Line chart: `dim_date[year]`/`[month]` (axis) x `[Total Revenue]` -- monthly
  trend / seasonality.
- Table: top 10 and bottom 10 products by `[Total Revenue]` (use a Top N
  filter on `dim_product[product_id]`), with `[Avg Review Score]` alongside --
  the "sells well but disappoints" view starts here.

**Page 2 -- Discount effect**
- Clustered column chart: discount band (create a calculated column on
  `fact_sales` bucketing `discount_pct` the same way as `queries/discount_effect.sql`)
  (axis) x units sold and `[Total Revenue]` (dual value) -- does deeper
  discounting move volume or just cut average price?
- Card: `[Avg Discount %]`.
- Callout/text box stating the discount_pct proxy caveat (see README --
  Olist has no list price or promo flag; this is a modeled proxy).

**Page 3 -- Sentiment**
- Gauge visual: `[Pct Negative Reviews]`, target line at a chosen threshold
  (e.g. 15%) -- the "sentiment gauge."
- Donut chart: review count by `Review Sentiment` (positive/negative/neutral).
- Bar chart: `dim_product[category_en]` x `[Pct Negative Reviews]`, sorted
  descending -- which categories disappoint customers most.
- Card: reference the imported `sentiment_results_table` for the ML model's
  macro-F1 and negative-class recall, as a "how much do we trust this
  signal" footnote.

**Page 4 -- Product drill-through**
- Set up as a Power BI **drill-through page**: right-click any product in
  Page 1/3's visuals > Drill through.
- Visuals: `[Total Revenue]`, `[Avg Review Score]`, `[Pct Negative Reviews]`
  for the selected product; a table of that product's reviews
  (`fact_reviews` filtered through `dim_order`/`fact_sales`).
- This is the page that answers "does this specific product sell well AND
  keep customers happy" in one view.

## 5. Filters (slicers)

Add a slicer panel (visible on every page via Sync Slicers, View > Sync
Slicers) with:
- `dim_date[year]` / `[month]` -- date range
- `dim_product[category_en]` -- category
- `dim_product[product_id]` -- product (searchable slicer)

## 6. Assembly steps

1. Open Power BI Desktop > Get Data > Text/CSV, import the six star-schema
   CSVs and `sentiment_results_table.csv` (Section 1).
2. Model view: draw the relationships from Section 2; mark `dim_date` as the
   date table.
3. New Table (Modeling tab) named `Measures`; paste in each DAX formula from
   Section 3.
4. Add a calculated column on `fact_sales` for the discount band (Page 2)
   using the same bucket edges as `queries/discount_effect.sql`:
   `Discount Band = SWITCH(TRUE(), fact_sales[discount_pct]=0, "0% (full price)", fact_sales[discount_pct]<=0.10, "1-10%", fact_sales[discount_pct]<=0.25, "10-25%", fact_sales[discount_pct]<=0.50, "25-50%", "50%+")`
5. Build the four pages and visuals from Section 4, then add the slicers
   from Section 5 and sync them across pages.
6. Set up the Page 4 drill-through filters (drag `product_id` into the
   drill-through well on Page 4).
7. Save as `sales_sentiment_analytics.pbix`.
