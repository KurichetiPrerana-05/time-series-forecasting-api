import pandas as pd


# ---------------------------------------------------------------------------
# Indian public holidays (fixed-date ones).  Used to build holiday_flag.
# FIX 1 (NEW): holiday_flag was listed as a required feature in the assignment
# but was completely absent from the original feature_engineering.py.
# ---------------------------------------------------------------------------
def _indian_holidays(years):
    dates = []
    for y in years:
        dates += [
            f"{y}-01-26",   # Republic Day
            f"{y}-08-15",   # Independence Day
            f"{y}-10-02",   # Gandhi Jayanti
            f"{y}-10-24",   # Diwali (approximate — shifts each year)
            f"{y}-11-01",   # Diwali (approximate alternate)
            f"{y}-12-25",   # Christmas
            f"{y}-01-01",   # New Year
        ]
    return pd.to_datetime(dates, errors='coerce').dropna()


def create_features(df):
    df = df.copy()

    # FIX 2: sort by date BEFORE shifting.  Without this, if the DataFrame is
    # not perfectly ordered (e.g. after a concat + merge), shift() computes
    # lags on the wrong rows, producing data leakage and garbage predictions.
    df = df.sort_values('date').reset_index(drop=True)

    # --- Lag features ---
    df['lag_1']  = df['sales'].shift(1)
    df['lag_7']  = df['sales'].shift(7)
    df['lag_30'] = df['sales'].shift(30)

    # --- Rolling statistics ---
    # FIX 3: original used rolling(7).mean() without min_periods, which
    # produces NaN for ALL rows where the full window isn't available (first 6
    # rows), then dropna() at the end discards them.  For short state-level
    # series this silently deletes a lot of training data.  min_periods=1
    # keeps partial windows; the lag-based dropna below still removes the
    # rows that are genuinely un-usable.
    df['rolling_mean_7']  = df['sales'].rolling(7,  min_periods=1).mean()
    df['rolling_std_7']   = df['sales'].rolling(7,  min_periods=2).std().fillna(0)
    df['rolling_mean_30'] = df['sales'].rolling(30, min_periods=1).mean()

    # --- Calendar features ---
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month']       = df['date'].dt.month
    df['quarter']     = df['date'].dt.quarter
    df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)

    # FIX 1 (continued): add holiday_flag
    years = range(df['date'].dt.year.min(), df['date'].dt.year.max() + 2)
    holiday_dates = _indian_holidays(years)
    df['holiday_flag'] = df['date'].isin(holiday_dates).astype(int)

    # Drop only the rows made un-usable by the longest lag (lag_30).
    # Using subset avoids discarding rows where only rolling_std is 0.
    df = df.dropna(subset=['lag_1', 'lag_7', 'lag_30'])

    return df