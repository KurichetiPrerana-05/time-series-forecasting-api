# 📈 Time Series Forecasting API

An end-to-end production-ready sales forecasting system that trains **4 machine learning models**, automatically selects the best one per state, and serves **8-week predictions** via a REST API with a live dashboard frontend.

---

## 🎯 Problem Statement

Forecast the next **8 weeks (56 days) of sales** for each US state using historical data. The system handles missing values, captures seasonality and trend, compares multiple models, and exposes predictions through a REST API.

---

## 🏗️ Project Structure

```
time-series-forecasting-api/
│
├── main.py                        # Training pipeline — runs all 4 models per state
├── frontend.html                  # Standalone dashboard UI
├── requirements.txt
├── README.md
│
├── api/
│   └── app.py                     # FastAPI server
│
├── src/
│   ├── data_preprocessing.py      # Load, clean, fill missing dates
│   ├── feature_engineering.py     # Lag, rolling, calendar, holiday features
│   ├── train_arima.py             # SARIMA model
│   ├── train_prophet.py           # Facebook Prophet model
│   ├── train_xgboost.py           # XGBoost with lag features
│   ├── train_lstm.py              # LSTM deep learning model
│   ├── model_selection.py         # Select best model by MAE
│   └── predict.py                 # Unified forecast dispatcher
│
├── utils/
│   └── metrics.py                 # MAE, RMSE, MAPE evaluation
│
├── models/
│   └── saved_models/
│       └── all_models.pkl         # All trained models + scalers (generated)
│
└── data/
    └── raw/
        └── Forecasting Case-Study.xlsx   # Input dataset (place here)
```

---

## 🤖 Models Implemented

| Model | Type | Strengths |
|---|---|---|
| **ARIMA / SARIMA** | Statistical | Handles trend + weekly seasonality |
| **Facebook Prophet** | Statistical + ML | Strong seasonality decomposition |
| **XGBoost** | Tree-based ML | Best with lag features, very fast |
| **LSTM** | Deep Learning | Captures long-range temporal patterns |

The best model per state is selected automatically based on **lowest MAE** on a held-out 20% test set.

---

## ⚙️ Feature Engineering

All features are created in `src/feature_engineering.py`:

| Feature | Description |
|---|---|
| `lag_1` | Sales 1 day ago |
| `lag_7` | Sales 7 days ago |
| `lag_30` | Sales 30 days ago |
| `rolling_mean_7` | 7-day rolling average |
| `rolling_std_7` | 7-day rolling standard deviation |
| `rolling_mean_30` | 30-day rolling average |
| `day_of_week` | 0 = Monday … 6 = Sunday |
| `month` | 1–12 |
| `quarter` | 1–4 |
| `is_weekend` | 1 if Saturday or Sunday |
| `holiday_flag` | 1 if Indian public holiday |

**No data leakage** — train/test split is strictly position-based (first 80% of dates = train, last 20% = test). No random shuffling.

---

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/time-series-forecasting-api.git
cd time-series-forecasting-api
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Place the dataset
Put `Forecasting Case-Study.xlsx` inside `data/raw/`.

---

## 🏋️ Training

Run the full training pipeline:

```bash
python main.py
```

This will:
- Load and preprocess the Excel data
- Engineer all features per state
- Train all 4 models per state
- Print MAE for each model
- Save all models + LSTM scalers to `models/saved_models/all_models.pkl`

Expected output:
```
🚀 Training for: Alabama
   Train rows: 1405  |  Test rows: 352
   ARIMA   MAE: 93,743,394.39
   Prophet MAE: 28,550,221.08
   XGBoost MAE: 1,123,196.91
   LSTM    MAE: 3,128,038.91
   ✅ Best model: XGBOOST

...

🎉 Training completed and all models saved successfully!
```

---

## 🌐 Running the API

```bash
uvicorn api.app:app --reload
```

API will be live at: **http://127.0.0.1:8000**

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/states` | List all available states |
| `GET` | `/predict/{state}` | Get 8-week forecast from all 4 models |
| `GET` | `/docs` | Auto-generated Swagger UI |

### Example Response — `/predict/New York`

```json
{
  "state": "New York",
  "best_model": "XGBOOST",
  "forecast_days": 56,
  "dates": ["2025-01-01", "2025-01-02", "..."],
  "forecasts": {
    "arima":   [820000.0, 815000.0, "..."],
    "prophet": [870000.0, 865000.0, "..."],
    "xgboost": [823000.0, 821000.0, "..."],
    "lstm":    [819000.0, 822000.0, "..."]
  },
  "errors": {
    "arima": null,
    "prophet": null,
    "xgboost": null,
    "lstm": null
  }
}
```

---

## 🖥️ Frontend Dashboard

Open `frontend.html` directly in your browser (no server needed for the frontend).

Make sure the FastAPI server is running first, then open the file and select any state.

**Dashboard features:**
- 4 individual model cards with mini forecast charts
- ★ BEST badge on the winning model
- 8-week total, daily average, and peak day per model
- Weekly comparison table across all 4 models
- CSV export with all model predictions

---

## 📦 Dependencies

```
pandas>=2.0
numpy>=1.24
openpyxl>=3.1
statsmodels>=0.14
prophet>=1.1
xgboost>=2.0
tensorflow>=2.13
scikit-learn>=1.3
fastapi>=0.110
uvicorn[standard]>=0.29
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 📊 Results Summary

XGBoost consistently outperforms other models across all states due to the strong signal in lag features. ARIMA and Prophet show much higher MAE because raw sales values are large in scale and the models struggle without feature normalization.

| Model | Typical MAE Range |
|---|---|
| ARIMA | 14M – 1,000M |
| Prophet | 2M – 133M |
| **XGBoost** | **98K – 9.5M** ✅ |
| LSTM | 226K – 16M |

---

## 👤 Author

**Prerana**
Data Science Assessment — End-to-End Time Series Forecasting System