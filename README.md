# Sales & Sentiment Analytics

SQL analytics + a sentiment ML pipeline on real e-commerce data, feeding one
business dashboard. Two questions: what sells, and how do customers feel
about it -- and where those two disagree.

## 1. Business problem

A retailer needs to know which products drive revenue, whether discounting
actually helps or just erodes price, and whether customer sentiment lines up
with sales. Combining SQL sales analytics with review-text sentiment surfaces
two specific risks a sales report alone can't see: products that **sell well
but disappoint** (churn risk) and products that **delight but under-sell**
(a marketing opportunity). `app.py`'s "Product drill-through" page and
`dashboard_spec.md`'s Page 4 both exist to answer that one question.

## 2. Data

**[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/olistbr/brazilian-ecommerce)**
-- ~99,441 orders, Sep 2016 - Oct 2018, from a real Brazilian marketplace.
Orders, order items, products, payments, customers, and review score + review
text all join on shared keys. Downloaded via a GitHub mirror of the same
public CSVs (Kaggle's own API requires an account token this environment
didn't have); row counts match the published dataset exactly.

**Two honest data limitations, stated up front rather than glossed over:**

- **No discount or list price field, and no COGS.** Olist doesn't publish an
  original/list price, a promo flag, or product cost. `etl.py` builds
  `discount_pct` as a *proxy*: how far a line item's price sits below that
  same product's own highest observed selling price in the dataset. "Margin"
  in this project means revenue / average selling price, not true gross
  margin -- there's no cost data to compute margin from. See `etl.py`'s
  module docstring and `queries/discount_effect.sql` for where this is used.
- **Reviews are in Portuguese; TextBlob's lexicon is English-only.** This
  isn't worked around (no translation step) -- it's kept and reported
  honestly, because it's a real, common mistake (applying an English tool to
  non-English text) and a genuine reason TF-IDF + a trained classifier beats
  an off-the-shelf lexicon here. See the sentiment results table below.

## 3. ETL + star schema

`etl.py` cleans types/dates, dedupes, and builds a star schema in SQLite
(`db/olist.db`):

```
dim_date (634 rows)        dim_product (32,951)        dim_customer (96,096)
        \                         |                            /
         \                        |                           /
          \-------------- dim_order (99,441) -----------------/
                                |         \
                                |          \
                        fact_sales      fact_reviews
                        (112,650,       (98,410, review
                         item grain)     grain, has text)
```

`dim_customer` is keyed on `customer_unique_id`, not `customer_id` -- Olist
mints a fresh `customer_id` per order, so `customer_id` would make every
customer look like a one-time buyer. `dim_order` carries status, delivery
lag, and aggregated payment info so `fact_sales` (item grain) doesn't repeat
order-level columns on every line item.

Run `python etl.py` (or the full pipeline below) to build it.

## 4. SQL insights (`queries/*.sql`, run by `sql_report.py`)

All numbers below are from delivered orders only (96,478 of 99,441 orders;
canceled/unavailable orders never shipped, so they're excluded from revenue).

**Revenue & buying patterns** (`revenue_by_category_month.sql`) -- total
delivered revenue is **R$13.2M** across 110,197 units. `health_beauty`,
`watches_gifts`, and `bed_bath_table` are the top three categories by
revenue.

**Discount effect** (`discount_effect.sql`) -- using the discount_pct proxy,
volume falls as discount depth increases, not the reverse:

| Discount band | Units sold | Revenue |
|---|---|---|
| 0% (full price) | 71,773 | R$8.67M |
| 1-10% | 13,911 | R$1.92M |
| 10-25% | 15,537 | R$1.81M |
| 25-50% | 8,131 | R$0.78M |
| 50%+ | 845 | R$0.04M |

Read this carefully, given the proxy: most products in this catalog show
little price variation across their sales history, so most volume sits at
"0% (full price)" by construction (a product sold at one price always scores
0% discount). The finding this *does* support: for products that do show
price variation, deeper discounting is not associated with higher volume in
this dataset -- there's no evidence here that discounting is an effective
lever, which is itself a useful (if negative) result for the business.

**Customer metrics** (`customer_metrics.sql`) -- average order value
**R$159.83**; repeat-purchase rate **3.0%** (2,801 of 93,358 customers with a
delivered order bought more than once). This matches what's publicly known
about Olist: it's a multi-seller marketplace with very low repeat buying,
which is itself a business-relevant finding, not a data-quality problem.

**Product performance** (`product_performance.sql`) -- top/bottom sellers by
revenue, joined to average review score (capped to products with >=5 units
sold, so the average isn't single-order noise). *Caveat:* Olist reviews are
recorded per **order**, not per line item, so a multi-product order's review
score is shared across every product in it -- a source-data limitation, not
something the query can fix.

**Sentiment by category** (`sentiment_by_category.sql`) -- ground-truth
(star-rating) negative-review rate by category. Highest: `fashion_male_clothing`
(26.1%), `office_furniture` (22.6%), `fashio_female_clothing` (22.5%),
`audio` (21.9%). This uses the star rating directly (not a model prediction)
because for categories that already have ratings, the real rating *is* the
signal -- the ML pipeline exists to predict this for text when no rating is
available yet, not to second-guess it where one already exists.

## 5. Sentiment ML pipeline (`sentiment.py`, `evaluate.py`)

**Label source (read this before the results table):** the ground-truth
label is the review's **star rating** (4-5 -> positive, 1-2 -> negative,
3 dropped as neutral) -- never TextBlob's own output. TextBlob is used only
as a separate lexicon *baseline*, scored against that same ground truth.
36,999 reviews have both a usable rating and review text (70.9% positive).

TF-IDF (unigrams+bigrams, fit **inside** an sklearn/imblearn `Pipeline`, so
it only ever sees training folds) feeds two classifiers: Multinomial Naive
Bayes with random oversampling, and Linear SVM with `class_weight="balanced"`
-- the two imbalance-handling strategies named in the brief, one per model.
Both are cross-validated (5-fold, on the train split only) before a single
held-out test-set evaluation.

### Results table (held-out test set, ground-truth labels)

| Model | Accuracy | Macro-F1 | Negative-class recall |
|---|---|---|---|
| Majority-class baseline | 70.9% | 0.415 | 0.0% |
| TextBlob baseline | 35.0% | 0.318 | 96.9% |
| Naive Bayes | 91.6% | 0.904 | 95.5% |
| **Linear SVM** | **93.2%** | **0.919** | 92.4% |

Macro-F1 is led with, not accuracy, because the majority-class baseline shows
exactly why accuracy alone misleads on skewed review data (70.9% accuracy,
0% negative recall -- it never catches an unhappy customer). Notice also
that TextBlob's baseline *loses* on raw accuracy (35.0%, worse than doing
nothing) while having the highest negative recall of any baseline (96.9%) --
another place where accuracy alone would mislead, in the opposite direction:
most Portuguese review text scores exactly 0.0 polarity (no English-lexicon
match), so the "positive requires polarity > 0" rule defaults to predicting
negative for almost everything, catching real unhappy customers by accident
while getting almost every positive review wrong.

If negative-class recall is the business priority ("catch every unhappy
customer, even at some precision cost"), Naive Bayes (95.5% recall) is the
better choice despite its slightly lower macro-F1 -- worth flagging as a
real trade-off, not a tie-break in favor of the "best" row.

## 6. Honesty / leakage check

A reference project claims 97% sentiment accuracy. Three traps investigated,
using this project's own data and pipeline:

**(a) Circular labels.** The same Naive Bayes pipeline was retrained to
predict **TextBlob's own labels** instead of ground truth, on the identical
train/test rows. Evaluated against TextBlob's own labels (what a circular
project would report): **86.9%** accuracy -- looks strong, because
predicting a deterministic text->label function is an easy learning problem.
Evaluated against **real ground truth**, that same model scores **46.1%** --
worse than just guessing the majority class (70.9%). High accuracy against a
label the model was trained to imitate does not mean the model learned real
sentiment; here it means the opposite.

**(b) TF-IDF leakage.** A vectorizer fit on train+test text (the leak) scored
93.1% vs. 93.0% for one fit on train only -- a +0.1 point inflation in this
case, small because vocabulary overlap between random train/test splits of
37k reviews is already high, but the direction is real and the check
confirms this project's actual `Pipeline` avoids it by construction (a
`Pipeline`'s `.fit()` only ever sees the training fold).

**(c) Imbalance illusion.** Always predicting the majority class ("positive")
scores 70.9% accuracy -- misleadingly high on a 71/29 skew -- with 0%
negative recall and 0.415 macro-F1. This is why every result in this project
leads with macro-F1 and negative recall, not accuracy.

**Honest headline:** Linear SVM, **macro-F1 0.919**, **negative-class recall
92.4%** (93.2% accuracy, reported for context, not led with) -- on
ground-truth labels, a held-out test set, and a `Pipeline` with no TF-IDF
leakage. A 97% claim isn't impossible in magnitude, but per (a)-(c) above,
an unverified 97% is far more likely a circular-label or imbalance artifact
than a proven result.

## 7. Dashboard

- **Streamlit fallback (`app.py`)** -- runs immediately after `run.py`, no
  extra software needed: `streamlit run app.py`. KPI row, revenue-by-category,
  discount-vs-volume, top/bottom products, % negative reviews by category,
  and the sales-vs-sentiment product drill-through, all filterable by
  category and month range.
- **Power BI (`dashboard_spec.md`)** -- the primary deliverable per the
  project brief. Full data model, DAX measures, four pages (Sales overview,
  Discount effect, Sentiment, Product drill-through), and step-by-step
  assembly instructions, built on the raw star-schema tables exported to
  `outputs/exports/star_schema/`.

## 8. Running it

```bash
pip install -r requirements.txt
python run.py               # ETL -> SQL exports -> sentiment ML -> plots/reports
streamlit run app.py        # fallback dashboard
```

`run.py` prints the results table and the honesty report shown above, saves
plots to `outputs/plots/`, and writes every dashboard-ready table (query
results + raw star-schema tables) to `outputs/exports/`.

## 9. Project structure

```
etl.py              raw CSVs -> SQLite star schema
queries/*.sql        revenue/discount/product/customer/sentiment SQL
sql_report.py         runs queries/*.sql, exports CSV + Parquet
sentiment.py          cleaning, TF-IDF, NB + SVM, TextBlob baseline, circular-label demo
evaluate.py            results table, plots, honesty/leakage report
run.py                  orchestrates all of the above
app.py                  Streamlit fallback dashboard
dashboard_spec.md        Power BI build guide
DEFENSE_NOTES.md         Q&A for defending this project
```

See [`DEFENSE_NOTES.md`](DEFENSE_NOTES.md) for the questions this project is
built to survive being grilled on.
