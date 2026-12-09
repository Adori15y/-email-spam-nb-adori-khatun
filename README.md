# Email Spam Classifier using Naive Bayes

An end-to-end Machine Learning NLP pipeline that classifies email bodies into **Spam** or **Ham** (legitimate email) using Naive Bayes algorithms and text vectorization techniques.

---

## Project Overview

Email spam filtering is a classic binary text classification problem. This project explores text and token patterns across **Ham** and **Spam** emails and evaluates **Bag-of-Words (`CountVectorizer`)**, **TF-IDF (`TfidfVectorizer`)**, and **Naive Bayes** classifiers (`MultinomialNB`, `BernoulliNB`) to build a reliable spam detection model.

### Class Labels

| Label | Class | Description |
| :---: | :---: | :--- |
| **0** | Ham | Legitimate / normal email |
| **1** | Spam | Unwanted / promotional / junk email |

---

## Dataset

- **Source:** [Emails for spam or ham classification SpamAssassin (Kaggle)](https://www.kaggle.com/datasets/bayes2003emails-for-spam-or-ham-classification-spamassassin)
- **Original source:** [Apache SpamAssassin Public Mail Corpus](https://www.kaggle.com/datasets/bayes2003/emails-for-spam-or-ham-classification-spamassassin)
- **File:** `email_text.csv.zip`
- **Total Records:** 5,640 emails (0 missing values, 0 duplicates)
- **Class Distribution:**
  - **Ham (0):** 4,072 emails (72.2%)
  - **Spam (1):** 1,568 emails (27.8%)

---

## Methodology & Pipeline

1. **Data Inspection & Cleaning:** Verified data types, checked for null/empty strings, and created unique `message_id` identifiers.
2. **Exploratory Data Analysis (EDA):**
   - Analyzed class imbalance between Ham and Spam emails.
   - Compared character length and word count distributions across classes.
   - Extracted features such as URL presence (`has_http`) and normalized numeric tokens (`escapenumber`).
   - Inspected top frequent words per class after removing English stop words.
3. **Train-Test Split:** Performed a stratified 80/20 split (`random_state=42`) *before* vectorization to prevent data leakage.
4. **Modeling & Tuning (`scikit-learn` Pipelines):**
   - `CountVectorizer` + `MultinomialNB`
   - `TfidfVectorizer` + `MultinomialNB`
   - `CountVectorizer (binary=True)` + `BernoulliNB`
   - N-gram (`ngram_range=(1, 2)`) and Laplace smoothing (`alpha`) tuning.
5. **Evaluation:** Evaluated models using **Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, ROC Curve, and Precision-Recall Curve**, paying special attention to **Precision** to avoid flagging legitimate emails as spam.

---

## Tech Stack

- **Language:** Python 3
- **Data Manipulation & Visualization:** NumPy, Pandas, Matplotlib, Seaborn
- **Machine Learning & NLP:** Scikit-learn
- **Environment:** Jupyter Notebook / VS Code / Kaggle

---

## How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Adori15y/-email-spam-nb-adori-khatun.git](https://github.com/Adori15y/-email-spam-nb-adori-khatun.git)
   cd email-spam-nb-adori-khatun
## 1.Install dependencies:
pip install numpy pandas matplotlib seaborn scikit-learn jupyter   

## 2.Run the notebook:
Place email_text.csv.zip in the project directory, open the notebook, and execute all cells in order.

## Evaluation Summary   
   | Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | TP | TN | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A: Count + MultinomialNB | 0.9778 | 0.9801 | 0.9395 | 0.9593 | 0.9875 | 0.9834 | 295 | 808 | 6 | 19 |
| B: TF-IDF + MultinomialNB | 0.9566 | 1.0000 | 0.8439 | 0.9154 | 0.9969 | 0.9926 | 265 | 814 | 0 | 49 |
| C: Binary + BernoulliNB | 0.9450 | 0.9532 | 0.8439 | 0.8953 | 0.9902 | 0.9609 | 265 | 801 | 13 | 49 |
| D: Numeric + GaussianNB | 0.2926 | 0.2816 | 0.9936 | 0.4388 | 0.5845 | 0.3532 | 312 | 18 | 796 | 2 |