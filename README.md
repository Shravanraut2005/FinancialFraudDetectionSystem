# 🔍 Financial Fraud Detection System
### Industry-Grade Machine Learning Pipeline | Internship Project

---

## 📌 Project Overview

This project presents a **comprehensive, end-to-end Financial Fraud Detection System** built using machine learning techniques. The system analyzes over **155,000 real-world financial transactions** across three datasets to detect fraudulent activities with high precision and recall.

The pipeline covers everything from raw data ingestion to model deployment readiness — including exploratory data analysis, feature engineering, class imbalance handling, multi-model training, evaluation, and an interactive fraud risk dashboard.

---


---

## 📊 Datasets Used

| Dataset | Records | Features | Fraud Rate |
|---|---|---|---|
| Synthetic Fraud Dataset | 50,000 | 14 | ~15% |
| Credit Card Fraud Dataset | 100,000 | 7 | ~10% |
| Financial Fraud Detection Dataset | 5,000 | 14 | ~20% |
| **Combined Total** | **155,000** | **Unified** | **~13%** |

---

## 🤖 Models Implemented

| Model | Type | Handles Imbalance |
|---|---|---|
| Logistic Regression | Baseline | SMOTE |
| Decision Tree | Tree-Based | SMOTE |
| Random Forest | Ensemble | SMOTE |
| Gradient Boosting (XGBoost) | Boosting | SMOTE |
| Multi-Layer Perceptron | Neural Network | SMOTE |

---


## 📈 Key Results

- **Best Model:** Random Forest with SMOTE
- **F1-Score (Fraud class):** ~0.94+
- **AUC-ROC:** ~0.98+
- **Precision:** ~0.93 | **Recall:** ~0.95

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Pandas, NumPy** — Data manipulation
- **Scikit-learn** — ML algorithms & evaluation
- **Imbalanced-learn (SMOTE)** — Class imbalance handling
- **XGBoost** — Gradient boosting
- **Matplotlib, Seaborn, Plotly** — Visualizations
- **Joblib** — Model persistence
- **Jupyter Notebook** — Interactive development

---

