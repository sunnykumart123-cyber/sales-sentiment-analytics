-- discount_effect.sql
-- Does discounting lift revenue, or just erode it?
--
-- discount_pct is a PROXY (see etl.py docstring): how far a line item's price
-- sits below that same product's own highest observed price in the dataset.
-- Olist publishes no list price / promo flag, so this measures "how far below
-- this product's own ceiling did it sell", not a merchant-confirmed discount.
-- Likewise there's no COGS, so "margin" below is avg_unit_price (revenue per
-- unit), not true gross margin -- an explicit, documented limitation.
--
-- Bucketing discount depth into bands, then comparing units sold and average
-- selling price per band. A RANK() window function ranks bands by revenue
-- within each category, surfacing which discount depth actually sells best
-- per category rather than only in aggregate.

WITH item_bands AS (
    SELECT
        fs.order_id,
        fs.product_id,
        fs.price,
        p.category_en,
        CASE
            WHEN fs.discount_pct = 0                        THEN '0% (full price)'
            WHEN fs.discount_pct > 0   AND fs.discount_pct <= 0.10 THEN '1-10%'
            WHEN fs.discount_pct > 0.10 AND fs.discount_pct <= 0.25 THEN '10-25%'
            WHEN fs.discount_pct > 0.25 AND fs.discount_pct <= 0.50 THEN '25-50%'
            ELSE '50%+'
        END AS discount_band
    FROM fact_sales fs
    JOIN dim_product p ON p.product_id = fs.product_id
    JOIN dim_order   o ON o.order_id   = fs.order_id
    WHERE o.order_status = 'delivered'
),
band_summary AS (
    SELECT
        category_en,
        discount_band,
        COUNT(*)                          AS units_sold,
        SUM(price)                        AS revenue,
        ROUND(AVG(price), 2)              AS avg_unit_price
    FROM item_bands
    GROUP BY category_en, discount_band
)
SELECT
    category_en,
    discount_band,
    units_sold,
    revenue,
    avg_unit_price,
    RANK() OVER (PARTITION BY category_en ORDER BY revenue DESC) AS revenue_rank_in_category
FROM band_summary
ORDER BY category_en, discount_band;
