"""
app.py — FastAPI forecast service
Returns predictions from all 4 models + highlights the best one.
"""

import traceback
import pickle
from datetime import date, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Sales Forecast API",
    description="8-week sales forecast per US state — all 4 models",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# Load saved artefacts
# ------------------------------------------------------------------
try:
    with open("models/saved_models/all_models.pkl", "rb") as f:
        payload = pickle.load(f)
except FileNotFoundError:
    raise RuntimeError("Model file not found. Run main.py first.")

all_model_objects = payload['all_model_objects']
lstm_scalers      = payload['lstm_scalers']    # ✅ load scalers from payload
model_names       = payload['model_names']
last_rows         = payload['last_rows']
FEATURES          = payload['features']

FORECAST_DAYS = 56


@app.get("/", tags=["Health"])
def home():
    return {"message": "Sales Forecast API is running ✅", "version": "2.0.0"}


@app.get("/states", tags=["Metadata"])
def list_states():
    return {"states": sorted(all_model_objects.keys())}


@app.get("/predict/{state}", tags=["Forecast"])
def predict(state: str):
    state_key = next(
        (k for k in all_model_objects if k.lower() == state.lower()), None
    )
    if state_key is None:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. Available: {sorted(all_model_objects.keys())}",
        )

    model_objects  = all_model_objects[state_key]
    best_model     = model_names[state_key]
    last_row       = last_rows[state_key]
    state_scalers  = lstm_scalers.get(state_key)  # ✅ scalers for this state

    from src.predict import dispatch_forecast

    # Shared date axis
    start_date = last_row['date'] + timedelta(days=1) \
        if hasattr(last_row['date'], 'day') else date.today()
    forecast_dates = [
        (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(FORECAST_DAYS)
    ]

    forecasts = {}
    errors    = {}

    for model_name, model_obj in model_objects.items():
        if model_obj is None:
            forecasts[model_name] = None
            errors[model_name]    = "Model object is None — training failed"
            continue
        try:
            preds = dispatch_forecast(
                model_name=model_name,
                model=model_obj,
                last_row=last_row,
                features=FEATURES,
                steps=FORECAST_DAYS,
                lstm_scalers=state_scalers,  # ✅ pass scalers every time
            )
            forecasts[model_name] = [round(v, 2) for v in preds]
            errors[model_name]    = None

        except Exception as e:
            print(f"\n❌ [{state_key}] {model_name.upper()} forecast FAILED:")
            traceback.print_exc()
            forecasts[model_name] = None
            errors[model_name]    = str(e)

    return JSONResponse({
        "state":         state_key,
        "best_model":    best_model.upper(),
        "forecast_days": FORECAST_DAYS,
        "dates":         forecast_dates,
        "forecasts":     forecasts,
        "errors":        errors,
    })