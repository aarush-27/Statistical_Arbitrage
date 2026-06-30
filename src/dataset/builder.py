import pandas as pd

from config import TICKERS

from src.data.loader import load_stock
from src.data.preprocessing import preprocess_data

from src.features.momentum import add_momentum_features
from src.features.trend import add_trend_features
from src.features.mean_reversion import add_mean_reversion_features
from src.features.volatility import add_volatility_features
from src.features.liquidity import add_liquidity_features

from src.labels.target import add_target


def build_dataset():

    all_data = []

    for ticker in TICKERS:

        print(f"Processing {ticker}...")

        df = load_stock(ticker)

        df = add_momentum_features(df)
        df = add_trend_features(df)
        df = add_mean_reversion_features(df)
        df = add_volatility_features(df)
        df = add_liquidity_features(df)

        df = add_target(df)

        df = preprocess_data(df)

        df["Ticker"] = ticker

        all_data.append(df)

    dataset = pd.concat(all_data, ignore_index=True)

    return dataset