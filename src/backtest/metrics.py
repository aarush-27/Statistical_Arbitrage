import numpy as np


def cumulative_returns(returns):
    """
    Compute cumulative return curve.
    """

    return np.cumprod(1 + returns) - 1


def annualized_return(returns, trading_days=252):
    """
    Compute annualized return.
    """

    total_return = np.prod(1 + returns)

    years = len(returns) / trading_days

    return total_return ** (1 / years) - 1


def annualized_volatility(returns, trading_days=252):
    """
    Compute annualized volatility.
    """

    return np.std(returns) * np.sqrt(trading_days)


def sharpe_ratio(returns, risk_free_rate=0, trading_days=252):
    """
    Compute annualized Sharpe Ratio.
    """

    excess_returns = returns - (risk_free_rate / trading_days)

    return (
        np.mean(excess_returns)
        / np.std(excess_returns)
    ) * np.sqrt(trading_days)


def max_drawdown(cumulative):
    """
    Compute maximum drawdown.
    """

    running_max = np.maximum.accumulate(cumulative)

    drawdown = (cumulative - running_max) / (1 + running_max)

    return np.min(drawdown)