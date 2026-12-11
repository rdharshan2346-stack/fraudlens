"""Load, clean and split the PaySim transaction log.

The raw file is ~470MB / 6.36M rows. To keep everything fast on a laptop,
load_stratified_sample() reads it in chunks and keeps a stratified fraction
of each chunk (by isFraud), so the final sample preserves the original
~0.13% fraud rate without ever holding the full file in memory at once.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATH = Path(__file__).resolve().parent.parent / "paysim" / "PS_20174392719_1491204439457_log.csv"

DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "nameOrig": "string",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "string",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def load_stratified_sample(csv_path=CSV_PATH, frac=0.2, chunksize=500_000, random_state=42):
    """Read the CSV in chunks, keeping a `frac` stratified sample of each chunk."""
    samples = []
    for chunk in pd.read_csv(csv_path, dtype=DTYPES, chunksize=chunksize):
        sampled = chunk.groupby("isFraud", observed=True).sample(
            frac=frac, random_state=random_state
        )
        samples.append(sampled)
    return pd.concat(samples, ignore_index=True)


def clean_data(df):
    """Drop exact duplicate rows and confirm there are no missing values."""
    df = df.drop_duplicates().reset_index(drop=True)
    missing = df.isna().sum()
    if missing.any():
        raise ValueError(f"Unexpected missing values:\n{missing[missing > 0]}")
    return df


def stratified_split(df, target="isFraud", test_size=0.2, random_state=42):
    """Train/test split stratified on the fraud label."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df[target], random_state=random_state
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    df = clean_data(load_stratified_sample())
    print(f"Sample shape: {df.shape}")
    print(f"Fraud rate: {df['isFraud'].mean():.4%}")
