-- revenue_by_category_month.sql
-- Buying patterns / seasonality: revenue and units sold per product category
-- per calendar month, plus each category's share of that month's total
-- revenue (window function) so we can spot seasonal category shifts.
--
-- Only 'delivered' orders count as realized revenue -- canceled/unavailable
-- orders never shipped, so including them would overstate sales.

SELECT
    d.year,
    d.month,
    d.month_name,
    p.category_en,
    COUNT(DISTINCT fs.order_id)                    AS orders,
    SUM(fs.price)                                   AS revenue,
    COUNT(*)                                        AS units_sold,
    ROUND(SUM(fs.price) * 1.0 / COUNT(*), 2)        AS avg_unit_price,
    ROUND(
        SUM(fs.price) * 100.0 /
        SUM(SUM(fs.price)) OVER (PARTITION BY d.year, d.month),
        2
    )                                                AS pct_of_month_revenue
FROM fact_sales fs
JOIN dim_product p ON p.product_id = fs.product_id
JOIN dim_order   o ON o.order_id   = fs.order_id
JOIN dim_date    d ON d.date_key   = o.date_key
WHERE o.order_status = 'delivered'
GROUP BY d.year, d.month, d.month_name, p.category_en
ORDER BY d.year, d.month, revenue DESC;
