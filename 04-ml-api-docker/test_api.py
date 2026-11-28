from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").status_code == 200


def test_predict_ok():
    example = client.get("/features").json()["example"]
    r = client.post("/predict", json={"features": example})
    assert r.status_code == 200
    assert 0 <= r.json()["probability"] <= 1


def test_predict_wrong_length():
    assert client.post("/predict", json={"features": [1.0, 2.0]}).status_code == 422
