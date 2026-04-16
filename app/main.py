from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import joblib
import pandas as pd
import tensorflow as tf

# -------------------------------
# ✅ CREATE APP FIRST (CRITICAL)
# -------------------------------
app = FastAPI(title="Churn Prediction API")

# -------------------------------
# Load Model & Preprocessor
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "notebooks", "models", "ann_model.h5")
preprocessor_path = os.path.join(BASE_DIR, "notebooks", "models", "preprocessor.pkl")

print("Model path:", model_path)
print("Exists:", os.path.exists(model_path))

# 👉 IMPORTANT: No raise here
model = None
preprocessor = None

try:
    model = tf.keras.models.load_model(model_path)
    preprocessor = joblib.load(preprocessor_path)
    print("Model and preprocessor loaded successfully")

except Exception as e:
    print("Error loading model:", e)


# -------------------------------
# Input Schema
# -------------------------------
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# -------------------------------
# Health Check
# -------------------------------
@app.get("/")
def home():
    return {"message": "API is running"}


# -------------------------------
# Prediction Endpoint
# -------------------------------
@app.post("/predict")
def predict(data: CustomerData):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Model not loaded properly")

    try:
        df = pd.DataFrame([data.dict()])
        processed = preprocessor.transform(df)

        prob = model.predict(processed)[0][0]
        pred = int(prob > 0.5)

        return {
            "churn_probability": float(prob),
            "churn_prediction": pred
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))