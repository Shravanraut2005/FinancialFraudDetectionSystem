"""
visualization.py
================
Reusable, publication-quality plotting functions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score

# ── Global Style ──────────────────────────────────────────────────────────────
PALETTE  = {'fraud': '#E74C3C', 'legit': '#2ECC71', 'accent': '#3498DB'}
FIGSIZE  = (12, 6)
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 120
})


def save_fig(fig, filename: str, out_dir: str = "../reports/figures/"):
    """Save a matplotlib figure to disk."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    print(f"Figure saved: {path}")


def plot_class_distribution(y, title: str = "Fraud Label Distribution",
                             save: bool = False, out_dir: str = "../reports/figures/"):
    counts = y.value_counts()
    labels = ['Not Fraud', 'Fraud']
    colors = [PALETTE['legit'], PALETTE['fraud']]
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)

    axes[0].pie(counts, labels=labels, colors=colors, autopct='%1.2f%%',
                startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    axes[0].set_title(title)

    bars = axes[1].bar(labels, counts, color=colors, edgecolor='white', linewidth=2)
    for bar, cnt in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                     f'{cnt:,}', ha='center', va='bottom', fontweight='bold')
    axes[1].set_ylabel('Transaction Count')
    axes[1].set_title('Class Counts')

    plt.suptitle('Class Imbalance Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save:
        save_fig(fig, 'class_distribution.png', out_dir)
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = False,
                              out_dir: str = "../reports/figures/"):
    num_df = df.select_dtypes(include='number').drop(
        columns=['is_fraud'], errors='ignore').iloc[:, :15]
    fig, ax = plt.subplots(figsize=(14, 10))
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                linewidths=0.5, ax=ax, center=0, square=True)
    ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'correlation_heatmap.png', out_dir)
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, model_name: str = "Model",
                           save: bool = False, out_dir: str = "../reports/figures/"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Fraud', 'Fraud'],
                yticklabels=['Not Fraud', 'Fraud'],
                linewidths=0.5, ax=ax)
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label',      fontweight='bold')
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        save_fig(fig, f'cm_{model_name.replace(" ", "_").lower()}.png', out_dir)
    plt.show()


def plot_roc_curves(trained_models: dict, X_test, y_test,
                    save: bool = False, out_dir: str = "../reports/figures/"):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = plt.cm.tab10.colors

    for i, (name, model) in enumerate(trained_models.items()):
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, color=colors[i], lw=2, label=f'{name} (AUC={auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontweight='bold')
    ax.set_ylabel('True Positive Rate',  fontweight='bold')
    ax.set_title('ROC Curves — All Models', fontsize=15, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='grey')
    plt.tight_layout()
    if save:
        save_fig(fig, 'roc_curves.png', out_dir)
    plt.show()


def plot_model_comparison(results_df: pd.DataFrame,
                           save: bool = False, out_dir: str = "../reports/figures/"):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    available = [m for m in metrics if m in results_df.columns]
    plot_df = results_df[available].copy()

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(plot_df))
    w = 0.15
    colors = plt.cm.Set2.colors

    for i, metric in enumerate(available):
        ax.bar(x + i * w, plot_df[metric], width=w, label=metric, color=colors[i])

    ax.set_xticks(x + w * (len(available) - 1) / 2)
    ax.set_xticklabels(plot_df.index, rotation=15, ha='right')
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison', fontsize=15, fontweight='bold')
    ax.legend(loc='upper right')
    ax.axhline(0.9, color='red', linestyle='--', linewidth=1, alpha=0.5, label='0.90 threshold')
    plt.tight_layout()
    if save:
        save_fig(fig, 'model_comparison.png', out_dir)
    plt.show()


def plot_feature_importance(model, feature_names: list, top_n: int = 20,
                             model_name: str = "Model",
                             save: bool = False, out_dir: str = "../reports/figures/"):
    if not hasattr(model, 'feature_importances_'):
        print(f"ℹ️  {model_name} does not support feature importance.")
        return
    importances = model.feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)[:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(fi)))
    bars = ax.barh(fi.index[::-1], fi.values[::-1], color=colors[::-1])
    ax.set_xlabel('Importance Score', fontweight='bold')
    ax.set_title(f'Top {top_n} Feature Importances — {model_name}',
                 fontsize=14, fontweight='bold')
    for bar, val in zip(bars, fi.values[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)
    plt.tight_layout()
    if save:
        save_fig(fig, f'feature_importance_{model_name.replace(" ","_").lower()}.png', out_dir)
    plt.show()


def plot_amount_distribution_by_fraud(df: pd.DataFrame,
                                       save: bool = False,
                                       out_dir: str = "../reports/figures/"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fraud_df  = df[df['is_fraud'] == 1]['amount'].clip(upper=df['amount'].quantile(0.99))
    legit_df  = df[df['is_fraud'] == 0]['amount'].clip(upper=df['amount'].quantile(0.99))

    axes[0].hist(legit_df, bins=60, color=PALETTE['legit'], alpha=0.7, label='Not Fraud', density=True)
    axes[0].hist(fraud_df, bins=60, color=PALETTE['fraud'], alpha=0.7, label='Fraud',     density=True)
    axes[0].set_xlabel('Transaction Amount')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Transaction Amount Distribution by Fraud Status')
    axes[0].legend()

    df.boxplot(column='amount', by='is_fraud', ax=axes[1],
               boxprops=dict(color='navy'), medianprops=dict(color='red'))
    axes[1].set_xlabel('Fraud Label (0=Not Fraud, 1=Fraud)')
    axes[1].set_ylabel('Transaction Amount')
    axes[1].set_title('Box Plot — Amount vs Fraud Label')
    plt.suptitle('')
    plt.tight_layout()
    if save:
        save_fig(fig, 'amount_distribution.png', out_dir)
    plt.show()
