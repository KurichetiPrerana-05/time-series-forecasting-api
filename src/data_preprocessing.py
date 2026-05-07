import pandas as pd


def load_data(path):
    df = pd.read_excel(path)

    # FIX 1: strip() whitespace BEFORE lowercasing — Excel headers often carry
    # hidden leading/trailing spaces that silently break exact-match renames.
    df.columns = df.columns.str.strip().str.lower()

    # FIX 2: original code used a hard-coded rename {'total': 'sales'} which
    # fails when the real column is called 'total sales' or 'Total'.
    # Use a flexible substring search so the rename is robust to minor variations.
    rename_map = {}
    for col in df.columns:
        if col == 'state':
            rename_map[col] = 'state'
        elif col == 'date':
            rename_map[col] = 'date'
        elif 'total' in col or 'sale' in col:
            rename_map[col] = 'sales'

    df = df.rename(columns=rename_map)

    required = {'state', 'date', 'sales'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Columns not found after rename: {missing}. "
            f"Actual columns in file: {list(df.columns)}"
        )

    return df


def preprocess(df):
    # FIX 3: errors='coerce' turns un-parseable date cells into NaT instead
    # of raising a hard crash; the dropna below discards those rows cleanly.
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['date'])

    # FIX 4: original stripped commas only.  Currency symbols (₹, $) and
    # stray spaces also cause pd.to_numeric / float() to fail.
    df['sales'] = (
        df['sales']
        .astype(str)
        .str.replace(',', '', regex=False)
        .str.replace(r'[^\d.\-]', '', regex=True)   # keep digits, dot, minus only
    )
    df['sales'] = pd.to_numeric(df['sales'], errors='coerce')

    df = df.sort_values(['state', 'date']).reset_index(drop=True)

    final_df = []
    for state in df['state'].unique():
        temp = df[df['state'] == state].copy()
        temp = temp.set_index('date')

        # FIX 5: duplicate dates cause asfreq() to raise InvalidIndexError.
        # Keep the first occurrence and drop the rest before reindexing.
        temp = temp[~temp.index.duplicated(keep='first')]
        temp = temp.asfreq('D')         # inserts missing calendar days as NaN

        temp['state'] = state           # re-label gap rows that lost the value

        # FIX 6: plain .interpolate() leaves NaNs at the series edges (no
        # neighbours).  Chain ffill() + bfill() to handle those boundary cases.
        temp['sales'] = (
            temp['sales']
            .interpolate(method='time')
            .ffill()
            .bfill()
        )

        temp = temp.reset_index()       # makes 'date' a regular column again
        final_df.append(temp)

    df = pd.concat(final_df, ignore_index=True).dropna(subset=['sales'])
    return df