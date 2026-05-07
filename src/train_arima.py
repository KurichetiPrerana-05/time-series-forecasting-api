import warnings
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


def train_arima(train_series):
    train_series = train_series.copy()

    # FIX 1: original did  `train_series.index = pd.DatetimeIndex(...)`  which
    # blindly re-labels the index without checking for duplicates or gaps.
    # If the index already has the right type this is a no-op; if it doesn't
    # (e.g. integer RangeIndex after a reset_index) this silently produces a
    # broken time axis.  Raise early with a clear message instead.
    if not isinstance(train_series.index, pd.DatetimeIndex):
        raise TypeError(
            "train_arima() requires a Series with a DatetimeIndex. "
            "Pass train.set_index('date')['sales'] from main.py."
        )

    # FIX 2: duplicate index entries crash asfreq(). Remove them first.
    train_series = train_series[~train_series.index.duplicated(keep='first')]

    # FIX 3: asfreq inserts NaN for any missing calendar days.
    # Interpolate + fill edges so SARIMAX never sees NaN values.
    train_series = train_series.asfreq('D')
    train_series = train_series.interpolate(method='time').ffill().bfill()

    # FIX 4: original used seasonal_order=(1,1,1,7) — the full seasonal MA
    # term frequently fails to converge on short or irregular daily series and
    # raises a LinAlgError / ConvergenceWarning.  Dropping the seasonal MA
    # term (set to 0) keeps weekly seasonality while staying stable.
    model = SARIMAX(
        train_series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 0, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    # FIX 5: original had no maxiter limit. Long daily series can take forever.
    # 200 iterations is sufficient for convergence in practice.
    return model.fit(disp=False, maxiter=200)