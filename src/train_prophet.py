import logging
import pandas as pd
from prophet import Prophet

# Suppress the verbose Stan / cmdstanpy output that clutters training logs
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)


def train_prophet(df):
    # FIX 1: original code did df[['date', 'sales']] which crashes with a
    # KeyError when main.py passes the feature-engineered DataFrame where
    # 'date' might have become the index (after set_index in ARIMA branch) or
    # is missing.  Detect both cases explicitly.
    if 'date' in df.columns:
        ds_col = df['date']
    elif isinstance(df.index, pd.DatetimeIndex):
        ds_col = df.index.to_series().reset_index(drop=True)
        df = df.reset_index(drop=True)
    else:
        raise KeyError(
            "DataFrame passed to train_prophet() must have a 'date' column "
            "or a DatetimeIndex."
        )

    df_p = pd.DataFrame({
        'ds': pd.to_datetime(ds_col.values),
        'y':  df['sales'].values,
    })

    # FIX 2: NaN y-values cause Prophet to crash with an unhelpful error.
    # Drop them here with a clear shape check for debugging.
    before = len(df_p)
    df_p = df_p.dropna(subset=['y'])
    if len(df_p) < before:
        print(f"  [Prophet] dropped {before - len(df_p)} NaN rows from training data.")

    # FIX 3: original used default Prophet() with no seasonality settings.
    # For weekly sales data, multiplicative mode handles scale-dependent
    # seasonality better (e.g. high-sales weeks have proportionally larger swings).
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,        # too granular / noisy for daily totals
        seasonality_mode='multiplicative',
    )

    model.fit(df_p)
    return model