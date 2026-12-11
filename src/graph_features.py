"""Graph features from the sender/receiver transaction network.

Fraud rings often show up as structure rather than as any single transaction:
a mule account funneling money to/from an unusually large set of
counterparties (captured by degree), or the same two accounts transacting
repeatedly (captured separately, since a degree count alone treats one
repeated pair the same as many one-off pairs).
"""
import networkx as nx
import pandas as pd


def build_transaction_graph(df):
    """Directed graph of nameOrig -> nameDest, weighted by transaction count."""
    edge_counts = df.groupby(["nameOrig", "nameDest"]).size()
    G = nx.DiGraph()
    for (src, dst), count in edge_counts.items():
        G.add_edge(src, dst, weight=count)
    return G


def add_graph_features(df):
    """Attach sender/receiver degree and repeat-link count to each row."""
    df = df.copy()
    G = build_transaction_graph(df)

    out_degree = pd.Series(dict(G.out_degree()))
    in_degree = pd.Series(dict(G.in_degree()))

    df["senderDegree"] = df["nameOrig"].map(out_degree).fillna(0).astype("int32")
    df["receiverDegree"] = df["nameDest"].map(in_degree).fillna(0).astype("int32")

    pair_counts = df.groupby(["nameOrig", "nameDest"]).size().rename("repeatLinkCount")
    df = df.merge(pair_counts, on=["nameOrig", "nameDest"], how="left")
    df["repeatLinkCount"] = df["repeatLinkCount"].astype("int32")
    return df


GRAPH_FEATURE_COLUMNS = ["senderDegree", "receiverDegree", "repeatLinkCount"]


def fit_transform_graph_features(train_df, test_df):
    """Fit degree/repeat-link stats on the training graph only, then apply
    them to both splits. Accounts only seen at test time get the "unseen"
    default (degree 0, repeat count 1) so no test-set structure leaks into
    the training features.
    """
    G = build_transaction_graph(train_df)
    out_degree = pd.Series(dict(G.out_degree()))
    in_degree = pd.Series(dict(G.in_degree()))
    pair_counts = train_df.groupby(["nameOrig", "nameDest"]).size().rename("repeatLinkCount")

    def transform(df):
        df = df.copy()
        df["senderDegree"] = df["nameOrig"].map(out_degree).fillna(0).astype("int32")
        df["receiverDegree"] = df["nameDest"].map(in_degree).fillna(0).astype("int32")
        df = df.merge(pair_counts, on=["nameOrig", "nameDest"], how="left")
        df["repeatLinkCount"] = df["repeatLinkCount"].fillna(1).astype("int32")
        return df

    return transform(train_df), transform(test_df)


if __name__ == "__main__":
    from src.data import clean_data, load_stratified_sample

    df = clean_data(load_stratified_sample())
    df = add_graph_features(df)
    print(df[["nameOrig", "nameDest"] + GRAPH_FEATURE_COLUMNS].describe())
    print(df.loc[df["isFraud"] == 1, GRAPH_FEATURE_COLUMNS].describe())
