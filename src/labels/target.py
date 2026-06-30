import pandas as pd


def add_target(df, horizon=1):
    """
    Add future return target.
    """

    df = df.copy()

    df["future_return"] = (
        df["Close"].shift(-horizon)
        / df["Close"]
    ) - 1

    return df