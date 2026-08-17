-- customer_metrics.sql
-- Business-level buying-pattern summary: average order value (AOV) and
-- repeat-purchase rate. Both keyed off customer_unique_id, since Olist mints
-- a fresh customer_id per order -- customer_id would make every "customer"
-- look like a one-time buyer.

WITH order_totals AS (
    SELECT
        o.order_id,
        o.customer_unique_id,
        SUM(fs.price + fs.freight_value) AS order_value
    FROM fact_sales fs
    JOIN dim_order o ON o.order_id = fs.order_id
    WHERE o.order_status = 'delivered'
    GROUP BY o.order_id, o.customer_unique_id
),
customer_order_counts AS (
    SELECT customer_unique_id, COUNT(*) AS n_orders
    FROM order_totals
    GROUP BY customer_unique_id
)
SELECT 'average_order_value' AS metric, ROUND(AVG(order_value), 2) AS value FROM order_totals
UNION ALL
SELECT 'total_customers', CAST(COUNT(*) AS REAL) FROM customer_order_counts
UNION ALL
SELECT 'repeat_customers', CAST(SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END) AS REAL) FROM customer_order_counts
UNION ALL
SELECT 'repeat_purchase_rate_pct',
       ROUND(100.0 * SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END) / COUNT(*), 2)
FROM customer_order_counts;
