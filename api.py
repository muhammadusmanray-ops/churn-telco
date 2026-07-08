from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Model load kiya
model = joblib.load('model.pkl')

# Sklearn version mismatch (1.8.0 vs 1.7.2) ka fix:
if not hasattr(model, 'multi_class'):
    model.multi_class = 'auto'

class CustomerData(BaseModel):
    features: list

@app.post("/predict")
def predict_churn(data: CustomerData):
    try:
        # Model was trained on Numpy arrays (after scaling), so we just pass the 2D list directly.
        prediction = model.predict([data.features])[0]
        probability = model.predict_proba([data.features])[0][1]

        return {
            "churn_prediction": int(prediction),
            "churn_probability": float(probability)
        }
    except Exception as e:
        import traceback
        return {"error": str(e), "traceback": traceback.format_exc()}
