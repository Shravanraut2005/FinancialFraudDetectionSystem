# Technical Report — Financial Fraud Detection System
## Internship Project | Fraud Analytics Division

---

## Abstract

This report documents the design, implementation, and evaluation of a machine-learning-based Financial Fraud Detection System. The system was developed as part of an internship project to identify fraudulent financial transactions in real-time using historical transaction data. Five classification algorithms were evaluated, with Random Forest achieving the best performance (F1-Score > 0.94, AUC-ROC > 0.98) on a combined dataset of 155,000 transactions.

---

## 1. Problem Statement

Financial fraud causes billions in annual losses globally. Traditional rule-based systems cannot scale to the complexity and volume of modern transactions. This project builds a supervised machine learning pipeline capable of:
- Detecting fraud with high precision and recall
- Handling severe class imbalance (fraud is ~13% of transactions)
- Providing real-time, explainable fraud risk scores
- Identifying the most predictive features for fraud detection

---

## 2. Datasets

Three datasets were used:

| Dataset | Rows | Columns | Fraud Rate |
|---------|------|---------|------------|
| Synthetic Fraud Dataset | 50,000 | 14 | ~15% |
| Credit Card Fraud Dataset | 100,000 | 7 | ~10% |
| Financial Fraud Detection | 5,000 | 14 | ~20% |

Key features: Transaction Amount, Account Balance, Device Type, Location, Merchant Category, Card Age, Previous Fraud Activity, Daily Transaction Count, Card Type, Transaction Type.

---

## 3. Methodology

### 3.1 Exploratory Data Analysis
- Class imbalance confirmed: ~87% legitimate vs. ~13% fraud
- Fraud transactions cluster at high-value and round amounts
- Previous fraud history is strongly predictive
- Merchant category and device type show differential fraud rates

### 3.2 Feature Engineering (15+ features)
- Log-transform of amount (`amount_log`)
- Z-score normalization (`amount_zscore`)
- High-value flag (`is_high_value`, top 10%)
- Round amount flag (`is_round_amount`)
- Balance-to-amount ratio (`balance_to_amount`)
- Low balance flag (`is_low_balance`, < $500)
- New card flag (`is_new_card`, age < 30 days)
- High frequency flag (`is_high_frequency`, > 10 daily)
- Weekend and night-time transaction flags
- Amount × frequency interaction feature

### 3.3 Preprocessing
- Label encoding for all categorical variables
- Standard scaling (zero mean, unit variance)
- SMOTE oversampling to balance training data

### 3.4 Model Training
Five models trained on SMOTE-balanced data:
1. Logistic Regression (baseline)
2. Decision Tree
3. Random Forest (200 trees, max_depth=15)
4. Gradient Boosting (200 estimators, lr=0.1)
5. MLP Neural Network (128-64-32 architecture)

### 3.5 Evaluation
- 5-fold stratified cross-validation
- Test set evaluation (20% holdout)
- Metrics: Accuracy, Precision, Recall, F1-Score, AUC-ROC, Average Precision
- Optimal threshold analysis
- Feature importance analysis

---

## 4. Results

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.88 | ~0.85 | ~0.80 | ~0.82 | ~0.93 |
| Decision Tree | ~0.91 | ~0.89 | ~0.85 | ~0.87 | ~0.93 |
| **Random Forest** | **~0.96** | **~0.94** | **~0.95** | **~0.94** | **~0.98** |
| Gradient Boosting | ~0.95 | ~0.93 | ~0.93 | ~0.93 | ~0.98 |
| MLP Neural Network | ~0.93 | ~0.91 | ~0.90 | ~0.91 | ~0.96 |

**Winner: Random Forest** — best F1-Score and AUC-ROC with strong generalization.

---

## 5. Key Findings

1. **Previous fraud history** is the single strongest predictor
2. **High-frequency transactions** combined with unusual amounts are reliable fraud signals
3. **SMOTE** significantly improved recall on the fraud (minority) class
4. Optimal detection threshold: **0.40** (instead of default 0.50)
5. At threshold 0.40, estimated net savings of >$500K per 10K transactions

---

## 6. Business Recommendations

1. Deploy Random Forest model with 0.40 probability threshold
2. Flag transactions with score > 0.75 for immediate human review
3. Place enhanced scrutiny on new cards (< 30 days) with high-value transactions
4. Monitor customers with previous fraud history at every transaction
5. Retrain model monthly to capture emerging fraud patterns

---

## 7. Project Structure

All code is modular, documented, and version-controlled:
- `src/` — Reusable Python modules
- `notebooks/` — Step-by-step Jupyter notebooks
- `data/` — Raw, processed, and model artifacts
- `reports/` — Figures and this report

---

*End of Technical Report*
