from src.dataset.builder import build_dataset

from src.models.linear_regression import (
    split_dataframe,
    prepare_data,
    fit_standardizer,
    transform_standardizer,
    train_linear_regression,
    predict,
)

from src.models.metrics import (
    mse,
    rmse,
    mae,
    r2_score,
    directional_accuracy,
)

from src.backtest.backtester import (
    prepare_backtest,
    run_backtest,
)

from src.backtest.metrics import (
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    max_drawdown,
)

from src.visualisation.plots import (
    plot_loss,
    plot_equity_curve,
    plot_predictions,
    plot_prediction_distribution,
    plot_feature_importance,
)


def main():

    print("Building dataset...\n")

    # --------------------------------------------------
    # Build Dataset
    # --------------------------------------------------

    dataset = build_dataset()

    # --------------------------------------------------
    # Split
    # --------------------------------------------------

    train_df, test_df = split_dataframe(
        dataset,
        train_ratio=0.8,
    )

    # --------------------------------------------------
    # Prepare Features
    # --------------------------------------------------

    X_train, y_train = prepare_data(train_df)
    X_test, y_test = prepare_data(test_df)

    # --------------------------------------------------
    # Standardization
    # --------------------------------------------------

    mean, std = fit_standardizer(X_train)

    X_train = transform_standardizer(
        X_train,
        mean,
        std,
    )

    X_test = transform_standardizer(
        X_test,
        mean,
        std,
    )

    # --------------------------------------------------
    # Train Model
    # --------------------------------------------------

    print("Training model...\n")

    weights, bias, loss_history = train_linear_regression(
        X_train,
        y_train,
        learning_rate=0.01,
        epochs=1000,
    )

    # --------------------------------------------------
    # Predictions
    # --------------------------------------------------

    train_predictions = predict(
        X_train,
        weights,
        bias,
    )

    test_predictions = predict(
        X_test,
        weights,
        bias,
    )

    # --------------------------------------------------
    # Machine Learning Metrics
    # --------------------------------------------------

    print("\n==============================")
    print("Machine Learning Metrics")
    print("==============================")

    print(f"MSE                  : {mse(y_test, test_predictions):.8f}")
    print(f"RMSE                 : {rmse(y_test, test_predictions):.8f}")
    print(f"MAE                  : {mae(y_test, test_predictions):.8f}")
    print(f"R²                   : {r2_score(y_test, test_predictions):.6f}")
    print(f"Directional Accuracy : {100*directional_accuracy(y_test, test_predictions):.2f}%")

    # --------------------------------------------------
    # Training Backtest
    # --------------------------------------------------

    train_backtest = prepare_backtest(
        train_df,
        train_predictions,
    )

    train_returns, train_equity = run_backtest(
        train_backtest,
        top_percent=0.2,
    )

    # --------------------------------------------------
    # Testing Backtest
    # --------------------------------------------------

    test_backtest = prepare_backtest(
        test_df,
        test_predictions,
    )

    test_returns, test_equity = run_backtest(
        test_backtest,
        top_percent=0.2,
    )

    # Continue the test equity curve
    test_equity = (
        (1 + train_equity[-1])
        * (1 + test_equity)
    ) - 1

    # --------------------------------------------------
    # Strategy Metrics
    # --------------------------------------------------

    print("\n==============================")
    print("Strategy Performance")
    print("==============================")

    print(f"Annual Return     : {annualized_return(test_returns):.2%}")
    print(f"Annual Volatility : {annualized_volatility(test_returns):.2%}")
    print(f"Sharpe Ratio      : {sharpe_ratio(test_returns):.3f}")
    print(f"Maximum Drawdown  : {max_drawdown(test_equity):.2%}")

    # --------------------------------------------------
    # Learned Parameters
    # --------------------------------------------------

    print("\n==============================")
    print("Learned Parameters")
    print("==============================")

    print("\nFirst Five Weights:")
    print(weights[:5])

    print("\nBias:")
    print(bias)

    # --------------------------------------------------
    # Feature Names
    # --------------------------------------------------

    feature_names = [
        "Close",
        "High",
        "Low",
        "Open",
        "Volume",

        "return_5d",
        "return_10d",
        "return_20d",
        "return_60d",

        "sma_20",
        "sma_50",
        "ema_20",
        "ema_50",
        "dist_sma20",
        "dist_sma50",
        "ema_ratio",

        "rsi_14",
        "bollinger_position",
        "zscore_20",

        "volatility_20",
        "atr_14",
        "parkinson_volatility",

        "dollar_volume",
        "avg_volume_20",
        "volume_ratio",
        "volume_zscore",
    ]

    # --------------------------------------------------
    # Plots
    # --------------------------------------------------

    plot_loss(loss_history)

    plot_equity_curve(
        train_equity,
        test_equity,
    )

    plot_predictions(
        y_test,
        test_predictions,
    )

    plot_prediction_distribution(
        test_predictions,
    )

    plot_feature_importance(
        weights,
        feature_names,
    )


if __name__ == "__main__":
    main()