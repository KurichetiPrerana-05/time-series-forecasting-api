import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler


def reshape(X):
    if isinstance(X, pd.DataFrame):
        X = X.values
    return X.reshape((X.shape[0], X.shape[1], 1))


def train_lstm(X_train, y_train, X_val=None, y_val=None):
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_arr = X_train.values if isinstance(X_train, pd.DataFrame) else np.array(X_train)
    y_arr = y_train.values if hasattr(y_train, 'values') else np.array(y_train)

    X_scaled = scaler_X.fit_transform(X_arr)
    y_scaled = scaler_y.fit_transform(y_arr.reshape(-1, 1))
    X_3d     = reshape(X_scaled)

    model = Sequential([
        Input(shape=(X_3d.shape[1], 1)),
        LSTM(64, activation='tanh', return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse')

    callbacks = [EarlyStopping(monitor='val_loss', patience=10,
                               restore_best_weights=True, verbose=0)]

    val_data = None
    if X_val is not None and y_val is not None:
        X_val_arr = X_val.values if isinstance(X_val, pd.DataFrame) else np.array(X_val)
        y_val_arr = y_val.values if hasattr(y_val, 'values') else np.array(y_val)
        X_val_s   = scaler_X.transform(X_val_arr)
        y_val_s   = scaler_y.transform(y_val_arr.reshape(-1, 1))
        val_data  = (reshape(X_val_s), y_val_s)

    model.fit(
        X_3d, y_scaled,
        epochs=100, batch_size=32,
        validation_split=0.1 if val_data is None else 0.0,
        validation_data=val_data,
        callbacks=callbacks,
        verbose=0,
    )

    # ✅ KEY FIX: return scalers separately so main.py saves them
    # in the pickle payload — NOT attached to the Keras model object.
    # Keras models don't reliably carry custom attributes through pickle.
    return model, scaler_X, scaler_y


def predict_lstm_iterative(model, scaler_X, scaler_y,
                            last_row: pd.Series, features: list,
                            steps: int = 56) -> list:
    """
    Roll-forward iterative forecast for LSTM.
    Scalers are passed in explicitly — they come from the pickle payload.
    """
    if 'sales_history' in last_row and last_row['sales_history'] is not None:
        history = list(last_row['sales_history'])
    else:
        history = [float(last_row['sales'])] * 30

    row   = last_row.to_dict()
    preds = []

    for _ in range(steps):
        feat_vec    = np.array([[row.get(f, 0.0) for f in features]], dtype=float)
        feat_vec    = np.nan_to_num(feat_vec, nan=0.0)
        feat_scaled = scaler_X.transform(feat_vec)
        feat_3d     = feat_scaled.reshape(1, feat_scaled.shape[1], 1)

        pred_scaled = float(model.predict(feat_3d, verbose=0)[0, 0])
        pred        = float(scaler_y.inverse_transform([[pred_scaled]])[0, 0])
        pred        = max(pred, 0.0)
        preds.append(pred)

        history.append(pred)
        row['lag_1']  = history[-1]
        row['lag_7']  = history[-7]  if len(history) >= 7  else float(np.mean(history))
        row['lag_30'] = history[-30] if len(history) >= 30 else float(np.mean(history))
        row['rolling_mean_7']  = float(np.mean(history[-7:]))
        row['rolling_std_7']   = float(np.std(history[-7:]))  if len(history) >= 2 else 0.0
        row['rolling_mean_30'] = float(np.mean(history[-30:]))

        next_date          = pd.Timestamp(row['date']) + pd.Timedelta(days=1)
        row['date']        = next_date
        row['day_of_week'] = next_date.dayofweek
        row['month']       = next_date.month
        row['quarter']     = next_date.quarter
        row['is_weekend']  = int(next_date.dayofweek >= 5)

    return preds