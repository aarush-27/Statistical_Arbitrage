import os
import yfinance as yf
from config import START_DATE,END_DATE,DATA_DIR,TICKERS

def download_data():
    os.makedirs(DATA_DIR,exist_ok=True)

    for ticker in TICKERS:
        print(f"Downloading {ticker} ...")

        df = yf.download(
            ticker,
            start = START_DATE,
            end = END_DATE,
            progress=False,
            auto_adjust=True
        )

        if df.empty:
            print(f"failed to download {ticker}")
            continue
        
        filepath = os.path.join(DATA_DIR,f"{ticker}.csv")
        if hasattr(df.columns, "droplevel"):
            df.columns = df.columns.droplevel(1)
        df.to_csv(filepath)
        print(f"Saved to {filepath} ")
    
    print("\nDownload complete")

