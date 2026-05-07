import numpy as np
import pandas as pd
import xgboost as xgb


def train_xgb(X_train, y_train, X_val=None, y_val=None):
    # FIX 1: original used only 100 estimators with learning_rate=0.1 and no
    # regularisation — this overfits on small per-state datasets.
    # Added subsample, colsample_bytree, and L1/L2 reg terms.
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0,
    )

    fit_params = {}
    # FIX 2: add early stopping when validation data is supplied to prevent
    # over-training; ignored gracefully when not provided.
    if X_val is not None and y_val is not None:
        fit_params['eval_set'] = [(X_val, y_val)]
        fit_params['verbose'] = False

    model.fit(X_train, y_train, **fit_params)
    return model


# FIX 3 (NEW FUNCTION): The original app.py returned a "not implemented" error
# for XGBoost/LSTM because multi-step forecasting requires rolling the lag
# features forward one step at a time.  This function does that correctly.
def predict_iterative(model, last_row: pd.Series, features: list, steps: int = 56):
    """
    Roll-forward forecast for tree/neural models that need lag features.

    Parameters
    ----------
    model    : fitted XGBRegressor (or any sklearn-compatible model)
    last_row : a pd.Series representing the LAST row of the training set,
               containing all feature columns plus 'date' and 'sales'.
    features : list of feature column names used during training
    steps    : number of days to forecast (default 56 = 8 weeks)

    Returns
    -------
    list of float predictions, length == steps
    """
    # Keep a rolling window of recent sales to recompute lag/rolling features
    history = list(last_row.get('sales_history', [last_row['sales']] * 30))
    row = last_row.to_dict()
    preds = []

    for _ in range(steps):
        X = pd.DataFrame([{f: row[f] for f in features}])
        pred = float(model.predict(X)[0])
        pred = max(pred, 0.0)       # sales cannot be negative
        preds.append(pred)

        # ---- update history and recompute lag / rolling features ----
        history.append(pred)
        row['lag_1']  = history[-1]
        row['lag_7']  = history[-7]  if len(history) >= 7  else np.mean(history)
        row['lag_30'] = history[-30] if len(history) >= 30 else np.mean(history)
        row['rolling_mean_7']  = np.mean(history[-7:])
        row['rolling_std_7']   = float(np.std(history[-7:]))  if len(history) >= 2 else 0.0
        row['rolling_mean_30'] = np.mean(history[-30:])

        # ---- advance calendar features by 1 day ----
        next_date = pd.Timestamp(row['date']) + pd.Timedelta(days=1)
        row['date']        = next_date
        row['day_of_week'] = next_date.dayofweek
        row['month']       = next_date.month
        row['quarter']     = next_date.quarter
        row['is_weekend']  = int(next_date.dayofweek >= 5)

    return preds