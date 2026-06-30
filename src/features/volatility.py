import pandas as pd
import numpy as np

def add_volatility_features(df):
    df = df.copy()

    # Daily returns
    daily_returns = df["Close"].pct_change()

    # Historical Volatility (20 days)
    df["volatility_20"] = daily_returns.rolling(window=20).std()

    # Average true range
    high_low = df["High"]-df["Low"]

    high_prev_close = (
        df["High"] - df["Close"].shift(1)
    ).abs()

    low_prev_close = (
        df["Low"] - df["Close"].shift(1)
    ).abs()

    true_range = pd.concat(
        [high_low, high_prev_close, low_prev_close],
        axis=1
    ).max(axis=1)

    df["atr_14"] = true_range.rolling(window=14).mean()

    # Parkinson Volatility
    log_hl = np.log(df["High"] / df["Low"])

    df["parkinson_volatility"] = (
        log_hl.rolling(window=20)
        .apply(lambda x: np.sqrt((x**2).mean()))
    )

    return df