"""
preprocessing.py
================
Data cleaning, encoding, and scaling utilities.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform initial data cleaning:
    - Remove duplicates
    - Handle missing values
    - Fix data types
    """
    original_shape = df.shape
    df = df.drop_duplicates()
    print(f"Removed {original_shape[0] - len(df)} duplicate rows")

    # Fill numeric nulls with median
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Fill categorical nulls with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    print(f"✅ Cleaning complete: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def encode_categoricals(df: pd.DataFrame, cat_columns: list, 
                          encoders: dict = None) -> tuple:
    """
    Label-encode categorical columns.
    Returns (encoded_df, encoders_dict)
    """
    df = df.copy()
    if encoders is None:
        encoders = {}
    for col in cat_columns:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_enc'] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    print(f"✅ Encoded {len(cat_columns)} categorical columns")
    return df, encoders


def scale_features(X_train, X_test):
    """Standard-scale numeric features."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train, y_train, random_state: int = 42):
    """Apply SMOTE oversampling to handle class imbalance."""
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"✅ SMOTE applied: {len(X_train):,} → {len(X_resampled):,} samples")
    print(f"   Fraud class: {y_resampled.sum():,} | Non-fraud: {(y_resampled==0).sum():,}")
    return X_resampled, y_resampled


def prepare_features(df: pd.DataFrame, target_col: str = 'is_fraud',
                     test_size: float = 0.2, random_state: int = 42,
                     use_smote: bool = True) -> dict:
    """
    Full feature preparation pipeline:
    1. Encode categoricals
    2. Train/test split
    3. Scale features
    4. Apply SMOTE
    Returns a dict with all splits and helpers.
    """
    # Identify and encode categorical columns (skip IDs and target)
    skip_cols = ['transaction_id', 'user_id', 'date', 'dataset_source', target_col]
    cat_cols   = [c for c in df.select_dtypes('object').columns if c not in skip_cols]

    df_encoded, encoders = encode_categoricals(df, cat_cols)

    # Build feature matrix
    drop_cols = skip_cols + cat_cols
    X = df_encoded.drop(columns=[c for c in drop_cols if c in df_encoded.columns])
    y = df_encoded[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    if use_smote:
        X_train_res, y_train_res = apply_smote(X_train_sc, y_train, random_state)
    else:
        X_train_res, y_train_res = X_train_sc, y_train

    return {
        'X_train': X_train_res,
        'X_test': X_test_sc,
        'y_train': y_train_res,
        'y_test': y_test,
        'X_train_raw': X_train,
        'X_test_raw': X_test,
        'feature_names': list(X.columns),
        'encoders': encoders,
        'scaler': scaler
    }
