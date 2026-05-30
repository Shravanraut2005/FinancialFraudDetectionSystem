"""
models.py
=========
Model definitions, training, and persistence.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings('ignore')


MODEL_REGISTRY = {
    'Logistic Regression': LogisticRegression(
        C=1.0, max_iter=1000, random_state=42, class_weight='balanced'),

    'Decision Tree': DecisionTreeClassifier(
        max_depth=10, min_samples_split=5, random_state=42, class_weight='balanced'),

    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        random_state=42, class_weight='balanced', n_jobs=-1),

    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42),

    'MLP Neural Network': MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), max_iter=300,
        alpha=0.001, random_state=42, early_stopping=True)
}


def train_model(model, X_train, y_train, model_name: str = "Model") -> object:
    """Train a single model and return it."""
    print(f"  Training {model_name}...", end=" ")
    model.fit(X_train, y_train)
    print("✅")
    return model


def train_all_models(X_train, y_train) -> dict:
    """Train all models in the registry."""
    print("🚀 Training all models...\n")
    trained = {}
    for name, model in MODEL_REGISTRY.items():
        trained[name] = train_model(model, X_train, y_train, name)
    print("\n✅ All models trained successfully!")
    return trained


def cross_validate_model(model, X, y, cv: int = 5) -> dict:
    """Run cross-validation and return metrics."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = {
        'accuracy':  cross_val_score(model, X, y, cv=skf, scoring='accuracy'),
        'f1':        cross_val_score(model, X, y, cv=skf, scoring='f1'),
        'roc_auc':   cross_val_score(model, X, y, cv=skf, scoring='roc_auc'),
        'precision': cross_val_score(model, X, y, cv=skf, scoring='precision'),
        'recall':    cross_val_score(model, X, y, cv=skf, scoring='recall'),
    }
    return {k: {'mean': v.mean(), 'std': v.std()} for k, v in scores.items()}


def save_model(model, model_name: str, save_dir: str):
    """Persist a trained model to disk."""
    os.makedirs(save_dir, exist_ok=True)
    safe_name = model_name.replace(' ', '_').lower()
    path = os.path.join(save_dir, f"{safe_name}.pkl")
    joblib.dump(model, path)
    print(f"💾 Saved: {path}")
    return path


def load_model(model_name: str, save_dir: str):
    """Load a persisted model from disk."""
    safe_name = model_name.replace(' ', '_').lower()
    path = os.path.join(save_dir, f"{safe_name}.pkl")
    return joblib.load(path)


def save_all_models(trained_models: dict, save_dir: str):
    """Save all trained models."""
    for name, model in trained_models.items():
        save_model(model, name, save_dir)
    print(f"\n✅ All {len(trained_models)} models saved to {save_dir}")


def predict_fraud_probability(model, X) -> np.ndarray:
    """Return fraud probability for each record."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return model.predict(X).astype(float)


def risk_score_to_label(prob: float,
                         high_thresh: float = 0.75,
                         low_thresh:  float = 0.30) -> str:
    """Map a fraud probability to a human-readable risk label."""
    if prob >= high_thresh:
        return '🔴 HIGH RISK'
    elif prob >= low_thresh:
        return '🟡 MEDIUM RISK'
    return '🟢 LOW RISK'
