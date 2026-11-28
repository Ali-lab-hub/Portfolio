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

## Deploy (free live demo)
Push to GitHub, then create a Web Service on Render.com or Fly.io pointing at the repo (Docker runtime). Add the live URL here:
**Live demo: _your-url_/docs**

## Design decisions
- Model and scaler are one sklearn `Pipeline`, so preprocessing can't drift between training and serving.
- Pydantic validates input; wrong-length input returns 422 instead of crashing.
- Training runs at image build time, so the container is self-contained.

## Next steps
- Model versioning, request logging, a CI workflow that runs `pytest` on every push.
- Note: demo only, not a medical tool.
