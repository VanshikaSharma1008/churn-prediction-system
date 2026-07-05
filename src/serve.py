import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Load the saved model + scaler ONCE when the server starts
model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")

app = FastAPI(title="Churn Prediction API")


# Define what a prediction request looks like (one row of features)
class Customer(BaseModel):
    features: list[float]


@app.get("/")
def home():
    return {"message": "Churn prediction API is running"}


@app.post("/predict")
def predict(customer: Customer):
    # Turn the incoming features into the shape the model expects
    X = pd.DataFrame([customer.features])

    # Scale them the SAME way we scaled training data
    X_scaled = scaler.transform(X)

    # Predict churn probability
    prob = model.predict_proba(X_scaled)[0][1]
    prediction = "churn" if prob >= 0.5 else "stay"

    return {
        "churn_probability": round(float(prob), 3),
        "prediction": prediction
    }