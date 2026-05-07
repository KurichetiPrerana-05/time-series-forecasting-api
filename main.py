import os
import pickle
import numpy as np

from src.data_preprocessing import load_data, preprocess
from src.feature_engineering import create_features
from src.train_arima import train_arima
from src.train_prophet import train_prophet
from src.train_xgboost import train_xgb
from src.train_lstm import train_lstm
from src.model_selection import select_best
from utils.metrics import evaluate

FEATURES = [
    'lag_1', 'lag_7', 'lag_30',
    'rolling_mean_7', 'rolling_std_7', 'rolling_mean_30',
    'day_of_week', 'month', 'quarter', 'is_weekend', 'holiday_flag',
]

# ------------------------------------------------------------------
# LOAD + PREPROCESS
# ------------------------------------------------------------------
df = load_data("data/raw/Forecasting Case-Study.xlsx")
df = preprocess(df)

all_model_objects = {}   # { state: { 'arima': obj, 'prophet': obj, ... } }
lstm_scalers      = {}   # { state: { 'scaler_X': ..., 'scaler_y': ... } }
model_names       = {}
last_rows         = {}

# ------------------------------------------------------------------
# TRAIN PER STATE
# ------------------------------------------------------------------
for state in df['state'].unique():
    print(f"\n🚀 Training for: {state}")

    temp = df[df['state'] == state].copy()
    temp = create_features(temp)

    split = int(len(temp) * 0.8)
    train = temp.iloc[:split].copy()
    test  = temp.iloc[split:].copy()

    print(f"   Train rows: {len(train)}  |  Test rows: {len(test)}")

    X_train, y_train = train[FEATURES], train['sales']
    X_test,  y_test  = test[FEATURES],  test['sales']

    # ── ARIMA ──────────────────────────────────────────────────
    try:
        arima_model = train_arima(train.set_index('date')['sales'])
        arima_pred  = arima_model.forecast(len(test))
        arima_mae   = evaluate(test['sales'].values, arima_pred)
        print(f"   ARIMA   MAE: {arima_mae:,.2f}")
    except Exception as e:
        print(f"   ARIMA   failed: {e}")
        arima_model, arima_mae = None, np.inf

    # ── PROPHET ────────────────────────────────────────────────
    try:
        prophet_model = train_prophet(train)
        future        = prophet_model.make_future_dataframe(periods=len(test))
        forecast_df   = prophet_model.predict(future)
        prophet_pred  = forecast_df['yhat'].tail(len(test)).values
        prophet_mae   = evaluate(test['sales'].values, prophet_pred)
        print(f"   Prophet MAE: {prophet_mae:,.2f}")
    except Exception as e:
        print(f"   Prophet failed: {e}")
        prophet_model, prophet_mae = None, np.inf

    # ── XGBOOST ────────────────────────────────────────────────
    try:
        xgb_model = train_xgb(X_train, y_train, X_test, y_test)
        xgb_pred  = xgb_model.predict(X_test)
        xgb_mae   = evaluate(y_test.values, xgb_pred)
        print(f"   XGBoost MAE: {xgb_mae:,.2f}")
    except Exception as e:
        print(f"   XGBoost failed: {e}")
        xgb_model, xgb_mae = None, np.inf

    # ── LSTM ───────────────────────────────────────────────────
    # ✅ FIX: train_lstm now returns (model, scaler_X, scaler_y)
    # We save the scalers separately in lstm_scalers — NOT on the model object.
    try:
        lstm_model, scaler_X, scaler_y = train_lstm(X_train, y_train, X_test, y_test)

        X_test_s    = scaler_X.transform(X_test.values)
        X_test_3d   = X_test_s.reshape(X_test_s.shape[0], X_test_s.shape[1], 1)
        lstm_pred_s = lstm_model.predict(X_test_3d, verbose=0).flatten()
        lstm_pred   = scaler_y.inverse_transform(lstm_pred_s.reshape(-1, 1)).flatten()
        lstm_mae    = evaluate(y_test.values, lstm_pred)
        print(f"   LSTM    MAE: {lstm_mae:,.2f}")
    except Exception as e:
        print(f"   LSTM    failed: {e}")
        lstm_model, scaler_X, scaler_y, lstm_mae = None, None, None, np.inf

    # ── MODEL SELECTION ────────────────────────────────────────
    results = {
        'arima':   arima_mae,
        'prophet': prophet_mae,
        'xgboost': xgb_mae,
        'lstm':    lstm_mae,
    }

    try:
        best_name = select_best(results)
    except ValueError as e:
        print(f"   ⚠️  {e} — skipping {state}")
        continue

    print(f"   ✅ Best model: {best_name.upper()}")

    all_model_objects[state] = {
        'arima':   arima_model,
        'prophet': prophet_model,
        'xgboost': xgb_model,
        'lstm':    lstm_model,
    }

    # ✅ FIX: store scalers separately, keyed by state
    lstm_scalers[state] = {
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
    }

    model_names[state] = best_name

    last_row = train.iloc[-1].copy()
    last_row['sales_history'] = list(train['sales'].values)
    last_rows[state] = last_row

# ------------------------------------------------------------------
# SAVE — scalers live in payload, NOT on the Keras model
# ------------------------------------------------------------------
os.makedirs("models/saved_models", exist_ok=True)

payload = {
    'all_model_objects': all_model_objects,
    'lstm_scalers':      lstm_scalers,       # ✅ saved separately here
    'model_names':       model_names,
    'last_rows':         last_rows,
    'features':          FEATURES,
}

with open("models/saved_models/all_models.pkl", "wb") as f:
    pickle.dump(payload, f)

print("\n🎉 Training completed and all models saved successfully!")