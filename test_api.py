
from fastapi.testclient import TestClient

from app import app


def test_health_endpoint():

    with TestClient(app) as client:

        response = client.get("/health")

        assert response.status_code == 200

        assert response.json() == {
            "status": "healthy"
        }


def test_predict_valid_ticket():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={
                "text": "I was charged twice"
            }
        )

        assert response.status_code == 200

        data = response.json()

        assert "category" in data
        assert "priority" in data
        assert "confidence" in data

        assert isinstance(data["category"], str)
        assert isinstance(data["priority"], str)

        assert 0 <= data["confidence"] <= 1


def test_empty_text():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={
                "text": ""
            }
        )

        assert response.status_code == 422


def test_whitespace_text():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={
                "text": "    "
            }
        )

        assert response.status_code == 422


def test_missing_text():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={}
        )

        assert response.status_code == 422
