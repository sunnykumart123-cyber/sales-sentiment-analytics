# Defense notes

Q&A pairs to be ready for if this project is grilled on.

---

**Q1. Why is the review's star rating a better ground-truth label than TextBlob's
own polarity output?**

Because a label has to come from something *independent of the model being
evaluated*, or "accuracy" just measures agreement with itself. The star
rating is the customer directly telling you how they felt -- it's ground
truth by definition, collected before any model touches the text. TextBlob's
polarity score is itself a prediction (a lexicon's guess at sentiment from
words), with its own error rate and, in this project, a specific known
failure mode: it's an English lexicon scoring mostly Portuguese text, so most
reviews get exactly 0.0 polarity (no vocabulary match). Training a
classifier to predict TextBlob's *output* and then reporting high accuracy
against that same output only shows the classifier learned to imitate
TextBlob's rule -- see `demonstrate_circular_labels()` in `evaluate.py`,
where that exact experiment gets 86.9% accuracy against TextBlob's labels
but only 46.1% against the real star-rating ground truth for the identical
model. The label source is the whole difference between measuring "did this
model learn customer sentiment" and "did this model learn to copy a lexicon."

---

**Q2. What does TF-IDF actually compute, and why not just use raw word counts?**

TF-IDF = term frequency x inverse document frequency, computed per
(word, document) pair. TF is how often a word appears in *this* review
(normalized by review length). IDF is `log(N / document_frequency)` -- N
total reviews divided by how many reviews contain that word at all, logged
so the effect doesn't blow up. A word in every review (like "produto",
Portuguese for "product") gets an IDF near zero, so its TF-IDF weight is
suppressed no matter how often it appears; a word that shows up in only a
handful of reviews (like "quebrado", "broken") keeps a high weight when it's
present. Raw counts would let universally common words dominate the feature
space with no sentiment signal; TF-IDF automatically down-weights exactly
the words that don't discriminate between classes, without needing a
hand-built stopword list. `min_df=3` (a word must appear in >=3 reviews) and
`max_df=0.9` (drop words in >90% of reviews) do a similar job as an extra
guardrail.

---

**Q3. Why is Multinomial Naive Bayes a strong baseline for text classification
specifically, given how simplistic its independence assumption is?**

Naive Bayes assumes every word's contribution to the class probability is
conditionally independent given the label -- clearly false for real language
(word order and co-occurrence matter). But two things save it for text: (1)
in high-dimensional, sparse feature spaces like TF-IDF vectors (thousands of
mostly-zero word-weight features per document), NB needs far fewer training
examples than a full joint model to estimate stable parameters, because it's
only ever estimating per-word, per-class probabilities, not a full
covariance structure between words. (2) Sentiment classification specifically
tends to be driven by strong individual keyword signals ("péssimo",
"adorei") more than by word interactions, so violating the independence
assumption costs less accuracy here than it would on a task that hinges on
compositional meaning. That's exactly what `outputs/plots/top_tfidf_features.png`
shows -- a short list of individually strong, sentiment-loaded words per
class, which is precisely the setting where NB's assumption doesn't hurt
much and its low sample complexity is a real advantage.

---

**Q4. Naive Bayes got 95.5% negative recall vs. Linear SVM's 92.4%, but SVM won
on macro-F1. Which one should actually ship?**

Depends what a false negative costs vs. a false positive, which is a
business call, not a modeling one -- I report both rather than picking a
single "winner" for exactly this reason. NB's oversampling pushes it toward
over-predicting the minority (negative) class, which is precisely why it
catches more true negatives (higher recall) at the cost of more false
negatives-labeled-as-negative (lower precision, more false alarms on
actually-positive reviews). SVM's `class_weight="balanced"` reweights the
loss function directly, without altering the data distribution, giving a
better precision/recall balance overall (higher macro-F1) but missing more
truly unhappy customers. If the downstream action for a "negative" flag is
cheap (e.g. an automated follow-up email), NB's higher recall is worth the
extra false positives. If it's expensive (e.g. escalating to a human agent),
SVM's better precision matters more.

---

**Q5. Why lead with macro-F1 instead of accuracy, when accuracy is what most
people ask for first?**

Because on skewed data, accuracy can be maximized by ignoring the minority
class entirely. `demonstrate_imbalance_illusion()` shows this directly:
always predicting "positive" (the majority, ~71% of labeled reviews) scores
70.9% accuracy -- competitive-looking on its face -- while catching zero
negative reviews (0% recall) and scoring only 0.415 macro-F1. Macro-F1
averages the F1 score *per class* with equal weight regardless of class
size, so a model that ignores the minority class gets punished for it
directly, instead of that failure being diluted by the majority class's
easy wins. For this business (catching unhappy customers), a metric that
lets you look good while missing every unhappy customer is actively
dangerous to lead with.

---

**Q6. Walk through exactly how you caught the circular-label trap -- what would
the reference project's number have actually been measuring?**

I reproduced the trap on purpose rather than just asserting it's wrong. I
took the identical train/test split and text used for the honest run, and
retrained the same Naive Bayes pipeline to predict TextBlob's *own* output
instead of the star-rating ground truth. Evaluated against TextBlob's
labels -- the framing a circular project would report -- that model scores
86.9% accuracy. Evaluated against real ground truth, the *same trained
model* scores 46.1%, worse than a naive majority-class guess (70.9%). The
gap is the whole story: 86.9% measures "how well did the model learn to
imitate a deterministic, mostly-broken-for-Portuguese lexicon function of
the text" -- an easy learning problem, since it's just approximating a fixed
rule -- not "how well did the model learn actual customer sentiment." A
reference project's high accuracy is only meaningful if you can confirm
what its evaluation labels actually came from; if they trace back to the
same tool that also generated the training labels, the number is measuring
self-consistency, not real-world performance.

---

**Q7. `discount_pct` isn't a real discount field -- how did you build it, and
what does that limitation mean for the discount-effect conclusion?**

Olist's raw data has no list price, no promo flag, and no cost data. I
built `discount_pct` in `etl.py` as: for each line item, how far its price
sits below that same `product_id`'s own highest observed selling price
anywhere in the dataset -- using the product's own price ceiling as a
stand-in "list price." A product that only ever sold at one price gets 0%
discount by construction, since there's no lower price to compare against.
That means most of the catalog sits in the "0% (full price)" band not
because those products were never discounted, but because they don't have
enough price variation in the data to measure a discount at all. The honest
conclusion is narrower than "discounting doesn't work": it's "among products
that *do* show price variation in this dataset, deeper discounting isn't
associated with higher volume" -- a real, useful, but scoped finding, not a
blanket claim about discounting in general.

---

**Q8. The TF-IDF vectorizer is inside a `Pipeline` -- what specifically would
go wrong if you fit it before the train/test split instead, and how much did
it actually matter here?**

Fitting the vectorizer on the full dataset lets it compute IDF (document
frequency) statistics and build its vocabulary using words that only appear
in the test set. The model never sees test *labels*, but it effectively
sees test *vocabulary weighting* -- a subtler leak than the classifier
directly seeing test rows, but still information the model shouldn't have
at train time, and it can inflate reported performance on the eval you're
trusting to reflect real-world generalization. I quantified it directly in
`demonstrate_tfidf_leakage()`: a vectorizer fit on train+test scored 93.1%
vs. 93.0% for one fit on train only -- a real but small +0.1 point
inflation here, because random splits of a 37k-review corpus already share
most of their vocabulary, so the leak has little new information to
exploit. The magnitude being small in this dataset doesn't make the leak
acceptable in general -- with a smaller corpus, more specialized vocabulary,
or a temporal (not random) split, the same leak could inflate results far
more. Using a `Pipeline` avoids the question entirely: `.fit()` on training
folds only, by construction, in cross-validation and in the final train/test
split alike.
