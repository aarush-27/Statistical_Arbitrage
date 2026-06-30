import os
import pandas as pd
from config import DATA_DIR

def load_stock(ticker):
    filepath = os.path.join(DATA_DIR,f"{ticker}.csv")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No data found for {ticker}")
    
    return pd.read_csv(filepath, parse_dates=["Date"])

def load_multiple_stocks(tickers):
    stock_data = {}
    for ticker in tickers:
        stock_data[ticker] = load_stock(ticker)
    
    return stock_data

