import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

bundle = joblib.load("model.joblib")
model, N = bundle["model"], len(bundle["feature_names"])

app = FastAPI(title="Breast Cancer Classifier API", version="1.0")


class PredictRequest(BaseModel):
    features: list[float] = Field(..., description=f"Exactly {N} numeric features, in the order from /features")


class PredictResponse(BaseModel):
    prediction: str
    probability: float


@app.get("/health")
def health():
    return {"status": "ok", "metrics": bundle["metrics"]}


@app.get("/features")
def features():
    return {"feature_names": bundle["feature_names"], "example": bundle["example"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.features) != N:
        raise HTTPException(422, f"Expected {N} features, got {len(req.features)}")
    proba = model.predict_proba([req.features])[0]
    idx = int(proba.argmax())
    return PredictResponse(prediction=bundle["classes"][idx], probability=round(float(proba[idx]), 4))
