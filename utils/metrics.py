"""
utils/metrics.py

FIX: This file was imported in main.py as `from utils.metrics import evaluate`
but was never provided in the submission — it would have caused an ImportError
at runtime.  Implemented here with MAE (primary), plus RMSE and MAPE as bonus.
"""

import numpy as np


def evaluate(y_true, y_pred) -> float:
    """
    Return Mean Absolute Error (MAE) — the primary selection metric.

    FIX: added guard for zero-length arrays and mismatched lengths, which
    can happen when ARIMA / Prophet slices the forecast window incorrectly.
    """
    y_true = np.array(y_true, dtype=float).flatten()
    y_pred = np.array(y_pred, dtype=float).flatten()

    if len(y_true) == 0 or len(y_pred) == 0:
        return float('inf')

    # Align lengths in case of off-by-one from Prophet's future dataframe
    min_len = min(len(y_true), len(y_pred))
    y_true  = y_true[:min_len]
    y_pred  = y_pred[:min_len]

    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.array(y_true, dtype=float).flatten()
    y_pred = np.array(y_pred, dtype=float).flatten()
    min_len = min(len(y_true), len(y_pred))
    return float(np.sqrt(np.mean((y_true[:min_len] - y_pred[:min_len]) ** 2)))


def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    y_true = np.array(y_true, dtype=float).flatten()
    y_pred = np.array(y_pred, dtype=float).flatten()
    min_len = min(len(y_true), len(y_pred))
    y_true  = y_true[:min_len]
    y_pred  = y_pred[:min_len]
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)