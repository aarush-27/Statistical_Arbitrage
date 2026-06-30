import numpy as np

def generate_positions(predictions, top_percent=0.2):
    """
    Generate long/short positions based on predicted returns.

    Long = 1
    Short = -1
    Flat = 0
    """

    n = len(predictions)

    positions = np.zeros(n)

    n_select = int(top_percent * n)

    sorted_indices = np.argsort(predictions)

    short_indices = sorted_indices[:n_select]

    long_indices = sorted_indices[-n_select:]

    positions[short_indices] = -1

    positions[long_indices] = 1

    return positions
