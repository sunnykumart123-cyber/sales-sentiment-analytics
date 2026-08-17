-- sentiment_by_category.sql
-- Sentiment distribution by product category, joined back to sales -- the
-- link between the two pillars of this project. Sentiment here is the
-- GROUND-TRUTH label (star rating -> pos/neg, 3-star dropped), computed
-- directly in SQL rather than from a model's predictions, because for a
-- "what do customers actually feel" business view the real rating IS the
-- signal; the ML models exist to predict this label from text when no
-- rating exists yet, not to replace it where it's already known.
--
-- Same order-level review caveat as product_performance.sql applies: a
-- review is one row per order, and an order can contain several products.

WITH order_products AS (
    SELECT DISTINCT fs.order_id, p.category_en
    FROM fact_sales fs
    JOIN dim_product p ON p.product_id = fs.product_id
),
review_sentiment AS (
    SELECT
        fr.order_id,
        CASE
            WHEN fr.review_score >= 4 THEN 'positive'
            WHEN fr.review_score <= 2 THEN 'negative'
            ELSE 'neutral'
        END AS sentiment
    FROM fact_reviews fr
)
SELECT
    op.category_en,
    COUNT(*)                                                      AS reviews,
    SUM(CASE WHEN rs.sentiment = 'positive' THEN 1 ELSE 0 END)    AS positive_reviews,
    SUM(CASE WHEN rs.sentiment = 'negative' THEN 1 ELSE 0 END)    AS negative_reviews,
    ROUND(100.0 * SUM(CASE WHEN rs.sentiment = 'negative' THEN 1 ELSE 0 END) / COUNT(*), 2)
                                                                    AS pct_negative
FROM order_products op
JOIN review_sentiment rs ON rs.order_id = op.order_id
GROUP BY op.category_en
HAVING COUNT(*) >= 20
ORDER BY pct_negative DESC;
