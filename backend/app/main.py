import numpy as np
from fastapi import FastAPI
import joblib
from datetime import datetime
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
from src.modeling.behavior_model import (
    BehaviorAdaptiveCreditModel,
    BehaviorAdaptiveConfig
)



app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Try to load the trained advanced model if exists
try:
    advanced_model = joblib.load("models/advanced_credit_model.pkl")
    print("Advanced AI model loaded!")
except:
    print("No trained advanced model found. Train first using /train/advanced")



# Load saved model
model = joblib.load("models/credit_model.pkl")
# Initialize Advanced AI Model
advanced_config = BehaviorAdaptiveConfig()
advanced_model = BehaviorAdaptiveCreditModel(config=advanced_config)
# In-memory history for advanced scores
history_advanced = []


# NOTE: You must train or load this model.
# For now, it will throw "Model not trained" if /score/advanced is called.



@app.get("/")
def home():
    return {"message": "Credit Scoring API is running!"}

@app.post("/score")
def score(customer_data: dict):
    df = pd.DataFrame([customer_data])        # Convert JSON → DataFrame
    prediction = model.predict(df)[0]         # 0 or 1
    score = float(model.predict_proba(df)[0][1])  # Probability score

    return {
        "creditworthiness_prediction": int(prediction),
        "creditworthiness_score": score
    }
from fastapi import HTTPException

@app.post("/score/advanced")
def score_advanced(payload: dict):
    """
    Advanced Dynamic Credit Scoring Endpoint
    Uses BehaviorAdaptiveCreditModel
    """

    try:
        static_features = payload.get("static_features", {})
        behavior_features = payload.get("behavior_features", {})

        result = advanced_model.predict_score(
            static_feature_vector=static_features,
            behavior_feature_vector=behavior_features
        )

        return {
            "status": "success",
            "model": "behavior_adaptive_ai",
            "result": result
        }

    except RuntimeError as e:
        return {
            "status": "error",
            "message": "Advanced model not trained yet. Train it before use.",
            "details": str(e)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train/advanced")
def train_advanced(payload: dict):
    """
    Train the Behavior-Adaptive AI model.
    Expects:
    {
        "static_features": [...],
        "behavior_features": [...],
        "labels": [...],
        "static_feature_names": [...],
        "behavior_feature_names": [...]
    }
    """

    try:
        static_features = np.array(payload["static_features"])
        behavior_features = np.array(payload["behavior_features"])
        labels = np.array(payload["labels"])

        static_feature_names = payload["static_feature_names"]
        behavior_feature_names = payload["behavior_feature_names"]

        # Train the new AI model
        advanced_model.fit(
            static_features=static_features,
            behavior_features=behavior_features,
            y_labels=labels,
            static_feature_names=static_feature_names,
            behavior_feature_names=behavior_feature_names,
        )

        # Save the model
        joblib.dump(advanced_model, "models/advanced_credit_model.pkl")

        return {"status": "success", "message": "Advanced model trained and saved."}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
