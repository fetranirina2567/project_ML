from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_predict_pikachu():
    response = client.get("/predict/pikachu")
    assert response.status_code == 200
    data = response.json()
    assert data["pokemon"] == "Pikachu"
    assert "taux_victoire_predit" in data
    assert 0 <= data["taux_victoire_predit"] <= 1


def test_predict_pokemon_inexistant():
    response = client.get("/predict/pokemonquinexistepas123")
    assert response.status_code == 404

