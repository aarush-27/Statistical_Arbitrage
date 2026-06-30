import numpy as np

def split_dataframe(dataset, train_ratio=0.8):
    split_index = int(len(dataset) * train_ratio)

    train_df = dataset.iloc[:split_index].copy()

    test_df = dataset.iloc[split_index:].copy()

    return train_df, test_df

def split_dataframe(dataset, train_ratio=0.8):
    split_index = int(len(dataset) * train_ratio)

    train_df = dataset.iloc[:split_index].copy()

    test_df = dataset.iloc[split_index:].copy()

    return train_df, test_df

def initialize_parameters(n_features):
    weights = np.zeros(n_features)
    bias = 0.0
    return weights,bias

def fit_standardizer(X):
    mean = np.mean(X, axis=0)

    std = np.std(X, axis=0)

    # Prevent division by zero
    std[std == 0] = 1

    return mean, std


def transform_standardizer(X, mean, std):
    return (X - mean) / std

def prepare_data(dataset):
    feature_columns = [
        col
        for col in dataset.columns
        if col not in [
            "Date",
            "Ticker",
            "future_return",
        ]
    ]

    X = dataset[feature_columns].to_numpy()
    y = dataset["future_return"].to_numpy()

    return X,y

def predict(X, weights, bias):
    """
    Compute predictions using the current model parameters.
    """

    predictions = np.dot(X, weights) + bias

    return predictions

def compute_loss(y_true, y_pred):
    """
    Compute Mean Squared Error.
    """

    loss = np.mean((y_true - y_pred) ** 2)

    return loss

def compute_gradients(X, y, predictions):

    n_samples = len(y)

    error = y - predictions

    dw = -(2 / n_samples) * np.dot(X.T, error)

    db = -(2 / n_samples) * np.sum(error)

    return dw, db

def update_parameters(weights, bias, dw, db, learning_rate):

    weights = weights - learning_rate * dw

    bias = bias - learning_rate * db

    return weights, bias

def train_linear_regression(
    X,
    y,
    learning_rate=0.01,
    epochs=1000,
):

    n_features = X.shape[1]

    weights, bias = initialize_parameters(n_features)

    loss_history = []

    for epoch in range(epochs):

        predictions = predict(X, weights, bias)

        loss = compute_loss(y, predictions)

        dw, db = compute_gradients(X, y, predictions)

        weights, bias = update_parameters(
            weights,
            bias,
            dw,
            db,
            learning_rate,
        )

        loss_history.append(loss)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss:.8f}")

    return weights, bias, loss_history