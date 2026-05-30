"""
data_loader.py
==============
Utility functions for loading and merging the fraud detection datasets.
"""

import os
import pandas as pd
import numpy as np


def load_synthetic_dataset(path: str) -> pd.DataFrame:
    """Load the synthetic fraud dataset (50,000 rows)."""
    df = pd.read_csv(path)
    df['dataset_source'] = 'synthetic'
    df = df.rename(columns={
        'Transaction_ID': 'transaction_id',
        'User_ID': 'user_id',
        'Transaction_Amount': 'amount',
        'Transaction_Type': 'transaction_type',
        'Date': 'date',
        'Account_Balance': 'account_balance',
        'Device_Type': 'device_type',
        'Location': 'location',
        'Merchant_Category': 'merchant_category',
        'Previous_Fraudulent_Activity': 'previous_fraud',
        'Daily_Transaction_Count': 'daily_txn_count',
        'Card_Type': 'card_type',
        'Card_Age': 'card_age',
        'Fraud_Label': 'is_fraud'
    })
    return df


def load_credit_card_dataset(path: str) -> pd.DataFrame:
    """Load the credit card fraud dataset (100,000 rows)."""
    df = pd.read_csv(path)
    df['dataset_source'] = 'credit_card'
    df = df.rename(columns={
        'TransactionID': 'transaction_id',
        'TransactionDate': 'date',
        'Amount': 'amount',
        'MerchantID': 'merchant_id',
        'TransactionType': 'transaction_type',
        'Location': 'location',
        'IsFraud': 'is_fraud'
    })
    # Fill missing columns with NaN for schema alignment
    for col in ['account_balance', 'device_type', 'merchant_category',
                'previous_fraud', 'daily_txn_count', 'card_type', 'card_age']:
        if col not in df.columns:
            df[col] = np.nan
    return df


def load_financial_dataset(path: str) -> pd.DataFrame:
    """Load the financial fraud detection dataset (5,000 rows)."""
    df = pd.read_csv(path)
    df['dataset_source'] = 'financial'
    df = df.rename(columns={
        'Transaction_ID': 'transaction_id',
        'Customer_ID': 'user_id',
        'Transaction_Date': 'date',
        'Transaction_Amount': 'amount',
        'Merchant_Category': 'merchant_category',
        'Payment_Method': 'transaction_type',
        'Device_Type': 'device_type',
        'Location': 'location',
        'Is_International': 'is_international',
        'Previous_Transactions': 'daily_txn_count',
        'Average_Spend': 'avg_spend',
        'Account_Age_Days': 'account_age_days',
        'Suspicious_Keyword': 'suspicious_keyword',
        'Fraudulent': 'is_fraud'
    })
    for col in ['account_balance', 'previous_fraud', 'card_type', 'card_age']:
        if col not in df.columns:
            df[col] = np.nan
    return df


def load_all_datasets(raw_data_path: str) -> dict:
    """Load all three datasets and return as a dictionary."""
    datasets = {}
    datasets['synthetic'] = load_synthetic_dataset(
        os.path.join(raw_data_path, 'synthetic_fraud_dataset1.csv'))
    datasets['credit_card'] = load_credit_card_dataset(
        os.path.join(raw_data_path, 'credit_card_fraud_dataset.csv'))
    datasets['financial'] = load_financial_dataset(
        os.path.join(raw_data_path, 'financial_fraud_detection_dataset.csv'))
    print(f"✅ Loaded datasets:")
    for name, df in datasets.items():
        fraud_pct = df['is_fraud'].mean() * 100
        print(f"   • {name:12s}: {len(df):>7,} rows | Fraud rate: {fraud_pct:.2f}%")
    return datasets


def merge_datasets(datasets: dict) -> pd.DataFrame:
    """Merge all datasets into a unified DataFrame."""
    common_cols = ['transaction_id', 'amount', 'transaction_type', 'date',
                   'account_balance', 'device_type', 'location', 'merchant_category',
                   'previous_fraud', 'daily_txn_count', 'card_type', 'card_age',
                   'is_fraud', 'dataset_source']
    frames = []
    for name, df in datasets.items():
        available = [c for c in common_cols if c in df.columns]
        frames.append(df[available])
    merged = pd.concat(frames, ignore_index=True)
    print(f"\n✅ Merged dataset: {len(merged):,} rows | "
          f"Fraud rate: {merged['is_fraud'].mean()*100:.2f}%")
    return merged
