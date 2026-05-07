"""
predict.py — unified forecast dispatcher for all 4 models
"""

import numpy as np
import pandas as pd


def forecast_arima(model, steps: int = 56) -> list:
    forecast = model.forecast(steps=steps)
    return [max(float(v), 0.0) for v in forecast]


def forecast_prophet(model, steps: int = 56) -> list:
    future      = model.make_future_dataframe(periods=steps)
    forecast_df = model.predict(future)
    preds       = forecast_df['yhat'].tail(steps).tolist()
    return [max(float(v), 0.0) for v in preds]


def forecast_xgboost(model, last_row: pd.Series, features: list,
                     steps: int = 56) -> list:
    from src.train_xgboost import predict_iterative
    return predict_iterative(model, last_row, features, steps)


def forecast_lstm(model, scaler_X, scaler_y,
                  last_row: pd.Series, features: list,
                  steps: int = 56) -> list:
    # ✅ FIX: scalers are now passed in explicitly from the payload
    from src.train_lstm import predict_lstm_iterative
    return predict_lstm_iterative(model, scaler_X, scaler_y,
                                  last_row, features, steps)


def dispatch_forecast(model_name: str, model, last_row: pd.Series,
                      features: list, steps: int = 56,
                      lstm_scalers: dict = None) -> list:
    """
    Single entry-point called by app.py.

    lstm_scalers: dict with keys 'scaler_X' and 'scaler_y' — required when
                  model_name == 'lstm'. Passed from the pickle payload.
    """
    if model_name == 'arima':
        return forecast_arima(model, steps)

    elif model_name == 'prophet':
        return forecast_prophet(model, steps)

    elif model_name == 'xgboost':
        return forecast_xgboost(model, last_row, features, steps)

    elif model_name == 'lstm':
        if lstm_scalers is None:
            raise ValueError(
                "lstm_scalers must be provided when model_name='lstm'. "
                "Pass payload['lstm_scalers'][state] from app.py."
            )
        return forecast_lstm(
            model,
            lstm_scalers['scaler_X'],
            lstm_scalers['scaler_y'],
            last_row, features, steps,
        )

    else:
        raise ValueError(
            f"Unknown model_name '{model_name}'. "
            f"Expected one of: arima, prophet, xgboost, lstm."
        )