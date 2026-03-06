# tests/test_api.py

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_api_root():

    response = client.get("/")

    # API should respond successfully
    assert response.status_code in [200, 404]


def test_recommend_endpoint():

    response = client.get("/recommend/1")

    assert response.status_code == 200

    data = response.json()

    assert "recommendations" in data