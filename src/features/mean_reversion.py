import pandas as pd

def add_mean_reversion_features(df):
    df = df.copy()

    # RSI (14 days)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain/avg_loss

    df["rsi_14"] = 100 - (100/(1+rs))

    # Bollinger Bands
    rolling_mean = df["Close"].rolling(window=20).mean()
    rolling_std = df["Close"].rolling(window = 20).std()

    upper_band = rolling_mean + 2*rolling_std
    lower_band = rolling_mean - 2*rolling_std

    df["bollinger_position"] = (
        df["Close"] - lower_band
        )/(upper_band-lower_band)

    # Rolling Z-score

    df["zscore_20"] = (df["Close"]-rolling_mean
                       )/rolling_std
    return df