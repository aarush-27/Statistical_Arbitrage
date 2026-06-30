import pandas as pd

def add_trend_features(df):
    df = df.copy()

    # Simple moving average
    df["sma_20"] = df["Close"].rolling(window=20).mean()
    df["sma_50"] = df["Close"].rolling(window=50).mean()

    # Exponential moving average
    df["ema_20"] = df["Close"].ewm(span = 20, adjust = False).mean()
    df["ema_50"] = df["Close"].ewm(span = 50, adjust = False).mean()

    # Distance from moving average
    df["dist_sma20"] = (df["Close"]-df["sma_20"])/df["sma_20"]
    df["dist_sma50"] = (df["Close"] - df["sma_50"]) / df["sma_50"]

    # EMA ratio
    df["ema_ratio"] = df["ema_20"] / df["ema_50"]

    return df