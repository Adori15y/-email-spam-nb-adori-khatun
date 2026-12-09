# Email Spam Classifier: One-Page Summary

**Problem.** Classify an email body as spam (1) or ham (0). This is binary text classification solved with Naive Bayes classifiers.

**Dataset.** SpamAssassin spam/ham corpus (Kaggle, from the Apache SpamAssassin Public Mail Corpus, Apache 2.0): 5,640 emails, 72.2% ham and 27.8% spam. No missing values, empty texts, duplicates or conflicting labels, so no rows were removed.

**Preprocessing.** Lowercase, numbers mapped to `escapenumber`, symbols removed, English stopwords removed (negations kept). A stratified 80/20 split (`random_state=42`) was made before fitting any vectorizer; vectorizers were fitted on training text only. Settings: alpha = 1.0, max_features = 20000, min_df = 2, unigrams.

**Models.**
- A: CountVectorizer + MultinomialNB
- B: TF-IDF + MultinomialNB
- C: Binary CountVectorizer + BernoulliNB
- D: 9 numerical email features + GaussianNB

**Best result.** Experiment A (Count + MultinomialNB) on the untouched test set (1,128 emails, 27.84% spam).

| Model | Acc | Prec | Rec | F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| A | 0.9778 | 0.9801 | 0.9395 | 0.9593 | 0.9875 | 6 | 19 |
| B | 0.9566 | 1.0000 | 0.8439 | 0.9154 | 0.9969 | 0 | 49 |
| C | 0.9450 | 0.9532 | 0.8439 | 0.8953 | 0.9902 | 13 | 49 |
| D | 0.2926 | 0.2816 | 0.9936 | 0.4388 | 0.5845 | 796 | 2 |

A majority-class baseline (always ham) scores 72.16% accuracy but catches no spam, so accuracy alone was not used to pick the model.

**Three findings.**
1. Word-based models (A, B, C) are far better than GaussianNB on numerical features (D), which overlap heavily between classes and are right-skewed (e.g. `url_tokens` skew 66.4).
2. Model A gave the best F1 balance. B ranks emails best (highest ROC-AUC and PR-AUC, zero false positives) but misses more spam at the 0.5 threshold (recall 0.8439).
3. Spam emails contain more `escapenumber` tokens on average (38.82 vs 16.01) and fewer contain `http` (54.91% vs 83.52%). These are associations in this corpus, not causes.

**Limitation.** The corpus is from 2002-2005 and partly pre-cleaned, so spam style, wording and formats differ from today's email. The results do not show the model is safe to filter current email. Results also come from a single train/test split without cross-validation or tuning.