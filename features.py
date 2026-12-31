import pandas as pd

def make_features(df, markets, items):
    return pd.DataFrame({
        "market": df["market"].map(markets.index),
        "item": df["item"].map(items.index),
        "month": pd.to_datetime(df["date"]).dt.month,
        "price": df["price"],
        "change_1m": df["price"] / df["lag1"] - 1,
        "change_3m": df["price"] / df["lag3"] - 1,
        "vs_6m_avg": df["price"] / df["avg6"] - 1,
    })
