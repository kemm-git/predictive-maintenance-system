import os
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import threading
import time

from concurrent.futures import ThreadPoolExecutor

# Create a shared thread pool just for logging
_logging_executor = ThreadPoolExecutor(max_workers=2)

# Add this import at the top of api.py
from logger import log_prediction

#Step 1 — Build the prediction API #This is the brain of the system. It loads your saved model and exposes a /predict endpoint that accepts sensor readings and returns a failure probability and alert level.

# Initialize FastAPI app
app = FastAPI(title="Pump Failure Prediction API")

# Load model, scaler, and threshold
# Make sure these .pkl files are in the same folder as api.py
#model = joblib.load("failure_model.pkl")
#scaler = joblib.load("scaler.pkl")

# If threshold.pkl exists, load it; otherwise use 0.3 as default
#if os.path.exists("threshold.pkl"):
#    threshold = joblib.load("threshold.pkl")
#else:
#    threshold = 0.3
#    print("Warning: threshold.pkl not found, using default 0.3")

# ===========================================
# Zero‑downtime hot‑reloading of the model
# ===========================================
_model_state = {}

def load_model_assets():
    """Load (or reload) the model, scaler, and threshold from disk."""
    _model_state["model"]  = joblib.load("failure_model.pkl")
    _model_state["scaler"] = joblib.load("scaler.pkl")
    if os.path.exists("threshold.pkl"):
        _model_state["threshold"] = joblib.load("threshold.pkl")
    else:
        _model_state["threshold"] = 0.3
    _model_state["loaded_at"] = time.time()
    print(f"✅ Model loaded at {time.ctime(_model_state['loaded_at'])}")

def model_watcher():
    """Background thread – checks every 30s if the model file changed."""
    last_modified = os.path.getmtime("failure_model.pkl")
    while True:
        time.sleep(30)
        try:
            current_modified = os.path.getmtime("failure_model.pkl")
            if current_modified != last_modified:
                print("\n🔄 New model detected – hot‑reloading...")
                load_model_assets()
                last_modified = current_modified
                print("✅ Hot‑swap complete. Zero downtime.")
        except Exception as e:
            print(f"Watcher error: {e}")

# Load the model once at startup
load_model_assets()

# Start the background watcher thread
_watcher = threading.Thread(target=model_watcher, daemon=True)
_watcher.start()




# Define the expected input data shape
class SensorReading(BaseModel):
    product_type: Optional[int] = None   # Now optional
    air_temp: float
    proc_temp: float
    rpm: float
    torque: float
    tool_wear: float

def engineer_features(r: SensorReading) -> list:
    """Recreate the exact same features used during training."""
    # Use 0 as default if product_type is missing
    prod_type = r.product_type if r.product_type is not None else 0
    temp_diff = r.proc_temp - r.air_temp
    power = r.torque * r.rpm
    torque_wear_ratio = r.torque / (r.tool_wear + 1)
    rpm_torque_interaction = r.rpm / (r.torque + 1)
    
    # wear_stage bins: [0-80]=0, [80-160]=1, [160-250]=2, >250=2
    if r.tool_wear < 80:
        wear_stage = 0
    elif r.tool_wear < 160:
        wear_stage = 1
    else:
        wear_stage = 2

    # The order must match the feature_cols used in training
    return [
        prod_type,
        r.air_temp,
        r.proc_temp,
        r.rpm,
        r.torque,
        r.tool_wear,
        temp_diff,
        power,
        torque_wear_ratio,
        rpm_torque_interaction,
        wear_stage
    ]

@app.get("/")
def root():
    return {"status": "Pump Failure Prediction API is running"}

@app.post("/predict")
def predict(reading: SensorReading):
    # Engineer features
    features = engineer_features(reading)
    
    # Scale features
    scaled = _model_state["scaler"].transform([features])          # <--- changed
   
    
    # Get failure probability
    prob = _model_state["model"].predict_proba(scaled)[0][1]       # <--- changed
    
    # Health score (0 = certain failure, 100 = perfect health)
    health_score = round((1 - prob) * 100)
    
    # Determine risk level based on probability
    if prob >= _model_state["threshold"]: 
        risk = "CRITICAL"
        alert = "FAILURE"
    elif prob >= 0.15:
        risk = "WARNING"
        alert = "WARNING"
    else:
        risk = "HEALTHY"
        alert = "NORMAL"
    
    # ===== INSERTED LINES START =====
    _logging_executor.submit(
    log_prediction,
    reading.model_dump(),          # ✅ correct Pydantic v2 method
    {
        "failure_probability": round(float(prob), 4),
        "health_score": health_score,
        "risk_level": risk
    }
)
    # ===== INSERTED LINES END =====
    
    return {
        "failure_probability": round(float(prob), 4),
        "health_score": health_score,
        "alert": alert,
        "risk_level": risk,
        "threshold_used": _model_state["threshold"]  
    }

@app.get("/health")
def health_check():
    return {
        "api": "online",
        "model": "loaded" if "model" in _model_state else "not loaded",
        "last_loaded": _model_state.get("loaded_at")
    }