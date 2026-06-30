import pandas as pd

def add_liquidity_features(df):
    df = df.copy()

    # Dollar Volume
    df["dollar_volume"] = df["Close"]*df["Volume"]

    # Avcerage Volume
    df["avg_volume_20"] = df["Volume"].rolling(window=20).mean()

    # Volume Ratio
    df["volume_ratio"] = df["Volume"]/df["avg_volume_20"]

    # Volume Z-score
    volume_std = (
        df["Volume"]
        .rolling(window=20)
        .std()
    )

    df["volume_zscore"] = (
        (df["Volume"] - df["avg_volume_20"])
        / volume_std
    )

    return df