import pandas as pd

def preprocess_data(df):

    df = df.copy()

    # Remove rows with NaN
    df = df.dropna()

    # Renumbering
    df = df.reset_index(drop=True)

    return df

