"""Feature engineering for PaySim fraud detection.

PaySim is a balance-conserving simulator: oldbalance - amount should equal
newbalance unless something broke that invariant. Fraudulent TRANSFER/CASH_OUT
transactions are exactly where it tends to break, so the balance-error terms
below are strong signals, not just arithmetic.
"""
import pandas as pd

BASE_NUMERIC_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def add_balance_error_features(df):
    """Deviation between expected and actual post-transaction balances."""
    df = df.copy()
    df["errorBalanceOrig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    return df


def add_account_emptied_flag(df):
    """Flags transactions that drain the sender's account to exactly zero."""
    df = df.copy()
    df["accountEmptied"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype("int8")
    return df


def add_merchant_dest_flag(df):
    """PaySim prefixes merchant account ids with 'M'; merchants are never fraud victims."""
    df = df.copy()
    df["destIsMerchant"] = df["nameDest"].str.startswith("M").astype("int8")
    return df


def encode_type(df):
    """One-hot encode the transaction type (PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN)."""
    df = df.copy()
    type_dummies = pd.get_dummies(df["type"], prefix="type", dtype="int8")
    return pd.concat([df, type_dummies], axis=1)


def build_features(df):
    """Apply all feature engineering steps and return the enriched dataframe."""
    df = add_balance_error_features(df)
    df = add_account_emptied_flag(df)
    df = add_merchant_dest_flag(df)
    df = encode_type(df)
    return df


def get_feature_columns(df):
    """Feature columns for modeling.

    Excludes nameOrig/nameDest (identifiers, used separately for graph
    features) and isFlaggedFraud, which is itself a rule-based fraud flag
    from the simulator and would leak the label if used as a feature.
    """
    type_cols = [c for c in df.columns if c.startswith("type_")]
    engineered = ["errorBalanceOrig", "errorBalanceDest", "accountEmptied", "destIsMerchant"]
    return ["step"] + BASE_NUMERIC_FEATURES + engineered + type_cols


if __name__ == "__main__":
    from src.data import clean_data, load_stratified_sample

    df = clean_data(load_stratified_sample())
    df = build_features(df)
    cols = get_feature_columns(df)
    print(f"Feature columns ({len(cols)}): {cols}")
    print(df[cols].describe().T)
