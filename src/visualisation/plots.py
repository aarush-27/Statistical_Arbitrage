import matplotlib.pyplot as plt
import numpy as np


def plot_loss(loss_history):
    """
    Plot training loss.
    """

    plt.figure(figsize=(8, 5))

    plt.plot(loss_history)

    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_equity_curve(train_curve, test_curve):
    """
    Plot a WorldQuant-style equity curve.

    Training period: Blue
    Testing period: Orange
    """

    plt.figure(figsize=(10, 5))

    # -----------------------------
    # Training Curve
    # -----------------------------
    train_x = np.arange(len(train_curve))

    plt.plot(
        train_x,
        train_curve,
        color="tab:blue",
        linewidth=2,
        label="Training",
    )

    # -----------------------------
    # Testing Curve
    # -----------------------------
    test_x = np.arange(
        len(train_curve) - 1,
        len(train_curve) + len(test_curve)
    )

    test_y = np.concatenate(
        ([train_curve[-1]], test_curve)
    )

    plt.plot(
        test_x,
        test_y,
        color="tab:orange",
        linewidth=2,
        label="Testing",
    )

    # -----------------------------
    # Train/Test Split
    # -----------------------------
    plt.axvline(
        x=len(train_curve) - 1,
        linestyle="--",
        color="gray",
        linewidth=1,
    )

    plt.title("Strategy Equity Curve")
    plt.xlabel("Trading Days")
    plt.ylabel("Cumulative Return")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_predictions(y_true, y_pred):
    """
    Actual vs Predicted Returns
    """

    plt.figure(figsize=(6, 6))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.3,
    )

    plt.title("Predicted vs Actual")

    plt.xlabel("Actual Return")
    plt.ylabel("Predicted Return")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_prediction_distribution(predictions):
    """
    Distribution of predictions.
    """

    plt.figure(figsize=(8, 5))

    plt.hist(
        predictions,
        bins=50,
    )

    plt.title("Prediction Distribution")

    plt.xlabel("Predicted Return")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()


def plot_feature_importance(weights, feature_names):
    """
    Plot learned feature weights.
    """

    plt.figure(figsize=(10, 6))

    plt.barh(
        feature_names,
        weights,
    )

    plt.title("Feature Importance")

    plt.xlabel("Weight")

    plt.tight_layout()
    plt.show()