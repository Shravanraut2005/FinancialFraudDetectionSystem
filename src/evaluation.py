"""
evaluation.py
=============
Model evaluation, metrics computation, and comparison utilities.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    average_precision_score
)


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Compute a full suite of classification metrics.
    """
    metrics = {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1-Score':  f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        metrics['AUC-ROC']      = roc_auc_score(y_true, y_prob)
        metrics['Avg Precision'] = average_precision_score(y_true, y_prob)
    return metrics


def evaluate_all_models(trained_models: dict, X_test, y_test) -> pd.DataFrame:
    """
    Evaluate all models and return a comparison DataFrame.
    """
    rows = []
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_prob = None
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)
        metrics['Model'] = name
        rows.append(metrics)

    df = pd.DataFrame(rows).set_index('Model')
    df = df[['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC', 'Avg Precision']]
    return df.sort_values('F1-Score', ascending=False)


def print_classification_report(y_true, y_pred, model_name: str = "Model"):
    """Print a formatted classification report."""
    print(f"\n{'='*60}")
    print(f"  Classification Report — {model_name}")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred,
                                 target_names=['Not Fraud', 'Fraud']))


def get_confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Return the confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def get_roc_data(y_true, y_prob) -> tuple:
    """Return (fpr, tpr, thresholds) for ROC curve plotting."""
    from sklearn.metrics import roc_curve
    return roc_curve(y_true, y_prob)


def get_pr_data(y_true, y_prob) -> tuple:
    """Return (precision, recall) arrays for Precision-Recall curve."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return precision, recall


def get_best_model(results_df: pd.DataFrame, metric: str = 'F1-Score') -> str:
    """Return the name of the best-performing model."""
    return results_df[metric].idxmax()
