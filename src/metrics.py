"""Evaluation metric used by the competition: Root Mean Squared Error (RMSE).

RMSE = sqrt( mean( (true_age - predicted_age)^2 ) )

Squaring makes large mistakes count much more than small ones: one error of
10 years adds 100 to the sum, while ten errors of 1 year add only 10.
"""
import numpy as np


def rmse(y_true, y_pred) -> float:
    """Return the RMSE between two equal-length sequences of numbers."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("Cannot compute RMSE of empty arrays")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("Inputs contain NaN or infinite values")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
