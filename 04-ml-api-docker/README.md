# ML Model Serving API (FastAPI + Docker)

A trained scikit-learn classifier (breast cancer dataset) served as a REST API, containerized and tested.
Focus: **shipping** a model, not just training it.

## Endpoints
- `GET /health`: status and model metrics
- `GET /features`: feature names and an example input
- `POST /predict`: `{"features": [30 floats]}` -> `{"prediction": "benign", "probability": 0.97}`
- Interactive docs at `/docs` (Swagger, auto-generated)

## Run locally
```bash
pip install -r requirements.txt
python train.py
uvicorn main:app --reload
pytest
```

## Run with Docker
```bash
docker build -t ml-api .
docker run -p 8000:8000 ml-api
```

## Results
Evaluated on a held-out test set (20% of the data, stratified split).

| Metric | Value |
|---|---|
| Accuracy | 0.9561 |
| ROC AUC | 0.9932 |

Example request to `/predict` and the API response:

<img width="1241" height="1082" alt="image" src="https://github.com/user-attachments/assets/d700867b-68d0-44b6-b60c-823f520b8ec5" />



**Note:** this is a demo of model serving on a public dataset, not a medical tool. Accuracy alone is not enough for a real screening task, where the cost of missing a malignant case (recall) matters most. That would be the first thing to examine next.
