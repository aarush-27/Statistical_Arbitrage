import numpy as np

from src.backtest.strategy import generate_positions


def prepare_backtest(dataset, predictions):
    """
    Attach model predictions to the dataset.
    """

    backtest = dataset.copy()

    backtest["prediction"] = predictions

    return backtest


def run_backtest(backtest, top_percent=0.2):
    """
    Run a daily long-short backtest.

    Returns
    -------
    portfolio_returns : np.ndarray
        Daily portfolio returns.

    equity_curve : np.ndarray
        Cumulative return curve.
    """

    portfolio_returns = []

    # Process one trading day at a time
    grouped = backtest.groupby("Date")

    for date, daily_data in grouped:

        predictions = daily_data["prediction"].to_numpy()

        future_returns = daily_data["future_return"].to_numpy()

        # Generate long/short positions
        positions = generate_positions(
            predictions,
            top_percent,
        )

        # Ignore stocks with zero position
        active = positions != 0

        if active.sum() == 0:
            portfolio_returns.append(0.0)
            continue

        # Average return of invested positions
        daily_return = np.mean(
            positions[active]
            * future_returns[active]
        )

        portfolio_returns.append(daily_return)

    portfolio_returns = np.array(portfolio_returns)

    # Build cumulative equity curve
    equity_curve = np.cumprod(1 + portfolio_returns) - 1

    return portfolio_returns, equity_curve