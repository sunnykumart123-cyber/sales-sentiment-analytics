-- product_performance.sql
-- Top and bottom sellers by revenue, each joined to its average review score,
-- so we can flag "sells well but disappoints" products (churn risk) vs
-- "delights but under-sells" products (marketing opportunity) -- the whole
-- point of pairing the SQL sales layer with the sentiment pipeline.
--
-- Caveat (documented): Olist reviews are recorded per ORDER, not per line
-- item. An order with several different products shares one review score
-- across all of them. This is a known simplification of the source data,
-- not something this query can fix -- avg_review_score is therefore a noisy
-- proxy for single-product orders and gets smoothed out for multi-item ones.

WITH product_reviews AS (
    SELECT
        fs.product_id,
        AVG(fr.review_score)   AS avg_review_score,
        COUNT(DISTINCT fr.review_id) AS review_count
    FROM fact_sales fs
    JOIN fact_reviews fr ON fr.order_id = fs.order_id
    GROUP BY fs.product_id
),
product_sales AS (
    SELECT
        fs.product_id,
        p.category_en,
        COUNT(*)            AS units_sold,
        SUM(fs.price)        AS revenue,
        ROUND(AVG(fs.price), 2) AS avg_unit_price
    FROM fact_sales fs
    JOIN dim_product p ON p.product_id = fs.product_id
    JOIN dim_order   o ON o.order_id   = fs.order_id
    WHERE o.order_status = 'delivered'
    GROUP BY fs.product_id, p.category_en
)
SELECT
    ps.product_id,
    ps.category_en,
    ps.units_sold,
    ps.revenue,
    ps.avg_unit_price,
    ROUND(pr.avg_review_score, 2) AS avg_review_score,
    pr.review_count,
    CASE WHEN pr.avg_review_score < 3 THEN 1 ELSE 0 END AS is_low_review_product
FROM product_sales ps
LEFT JOIN product_reviews pr ON pr.product_id = ps.product_id
-- keep products with at least 5 units sold so review averages aren't single-order noise
WHERE ps.units_sold >= 5
ORDER BY ps.revenue DESC;
