"""
feature_engineering.py
=======================
Domain-specific feature creation for fraud detection.
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-specific fraud detection features.
    """
    df = df.copy()

    # ── Amount-based features ──────────────────────────────────────────────
    if 'amount' in df.columns:
        df['amount_log']         = np.log1p(df['amount'])
        df['is_high_value']      = (df['amount'] > df['amount'].quantile(0.90)).astype(int)
        df['is_round_amount']    = (df['amount'] % 100 == 0).astype(int)
        df['amount_zscore']      = (df['amount'] - df['amount'].mean()) / (df['amount'].std() + 1e-9)

    # ── Balance-based features ─────────────────────────────────────────────
    if 'account_balance' in df.columns:
        df['balance_log']        = np.log1p(df['account_balance'].fillna(0).clip(lower=0))
        df['balance_to_amount']  = df['account_balance'].fillna(0) / (df['amount'] + 1)
        df['is_low_balance']     = (df['account_balance'].fillna(0) < 500).astype(int)

    # ── Card age feature ───────────────────────────────────────────────────
    if 'card_age' in df.columns:
        df['card_age_filled']    = df['card_age'].fillna(df['card_age'].median())
        df['is_new_card']        = (df['card_age_filled'] < 30).astype(int)

    # ── Transaction frequency feature ─────────────────────────────────────
    if 'daily_txn_count' in df.columns:
        df['daily_txn_count_f']  = df['daily_txn_count'].fillna(1)
        df['is_high_frequency']  = (df['daily_txn_count_f'] > 10).astype(int)

    # ── Previous fraud flag ────────────────────────────────────────────────
    if 'previous_fraud' in df.columns:
        df['prev_fraud_flag']    = df['previous_fraud'].fillna(0)

    # ── Date/time features ─────────────────────────────────────────────────
    if 'date' in df.columns:
        try:
            dt = pd.to_datetime(df['date'], dayfirst=False, errors='coerce')
            df['txn_hour']       = dt.dt.hour.fillna(12)
            df['txn_day_of_week'] = dt.dt.dayofweek.fillna(2)
            df['txn_month']      = dt.dt.month.fillna(6)
            df['is_weekend']     = (df['txn_day_of_week'] >= 5).astype(int)
            df['is_night_txn']   = ((df['txn_hour'] >= 22) | (df['txn_hour'] <= 5)).astype(int)
        except Exception:
            pass

    # ── Amount × frequency interaction ────────────────────────────────────
    if 'amount_log' in df.columns and 'daily_txn_count_f' in df.columns:
        df['amount_x_frequency'] = df['amount_log'] * df['daily_txn_count_f']

    print(f"✅ Feature engineering complete: {df.shape[1]} total columns")
    return df


def get_feature_columns(df: pd.DataFrame, target: str = 'is_fraud') -> list:
    """
    Return the list of numeric engineered feature columns safe to use in modeling.
    """
    skip = ['transaction_id', 'user_id', 'date', 'dataset_source',
            target, 'merchant_id']
    numeric_cols = df.select_dtypes(include=['float64', 'int64', 'int32']).columns.tolist()
    return [c for c in numeric_cols if c not in skip and not c.endswith('_raw')]
