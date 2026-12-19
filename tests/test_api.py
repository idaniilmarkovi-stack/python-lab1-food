"""Тесты сервиса: TestClient вызывает приложение напрямую, без запуска uvicorn."""
from fastapi.testclient import TestClient

from src.api.main import app

VALID = {"category": "Candy", "ingredients": "sugar, cocoa butter, milk, lecithin",
         "package_weight_g": 100.0, "modified_date": "2024-03-01", "data_source": "LI"}


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"
    assert body["features_rows"] == api_env.rows
    assert body["model_version"].startswith("hgb-light")


def test_health_without_model(api_env_no_model):
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["model_loaded"] is False
    assert body["status"] == "degraded"
    assert body["model_version"] is None


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/Candy/stats")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"group", "records", "median", "mean", "missing_pct"}
    assert body["group"] == "Candy"
    assert body["records"] == 30                 # все записи группы, в том числе без цели
    assert body["missing_pct"] == 6.67           # 2 пропуска из 30
    assert 25 < body["median"] < 35


def test_group_stats_name_with_special_chars(api_env):
    """Имя с пробелами и «&» приходит в пути в закодированном виде."""
    with TestClient(app) as client:
        response = client.get("/groups/ice%20cream%20%26%20frozen%20yogurt/stats")
    assert response.status_code == 200
    assert response.json()["group"] == "Ice Cream & Frozen Yogurt"


def test_group_unknown(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/Candi/stats")
    assert response.status_code == 404
    assert "Candy" in response.json()["detail"]          # подсказка с похожим названием


def test_top_limit(api_env):
    with TestClient(app) as client:
        response = client.get("/features/top", params={"limit": 5})
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 5
    assert set(rows[0]) == {"feature", "importance"}


def test_top_limit_invalid(api_env):
    with TestClient(app) as client:
        assert client.get("/features/top", params={"limit": 0}).status_code == 422
        assert client.get("/features/top", params={"limit": "abc"}).status_code == 422


def test_predict_ok(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], float)
    assert body["prediction"] > 0
    assert body["unit"] == "г или мл"


def test_predict_without_weight(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json={**VALID, "package_weight_g": None})
    assert response.status_code == 200


def test_predict_accepts_number_as_text(api_env):
    """Окно передаёт число так, как оно введено."""
    with TestClient(app) as client:
        response = client.post("/predict", json={**VALID, "package_weight_g": "250.5"})
    assert response.status_code == 200


def test_predict_invalid(api_env):
    with TestClient(app) as client:
        negative = client.post("/predict", json={**VALID, "package_weight_g": -5})
        letters = client.post("/predict", json={**VALID, "package_weight_g": "abc"})
        extra = client.post("/predict", json={**VALID, "color": "red"})
        bad_source = client.post("/predict", json={**VALID, "data_source": "XX"})
        future = client.post("/predict", json={**VALID, "modified_date": "2999-01-01"})
    for response in (negative, letters, extra, bad_source, future):
        assert response.status_code == 422
    assert extra.json()["detail"][0]["loc"][-1] == "color"


def test_predict_unknown_category(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json={**VALID, "category": api_env.unknown})
    assert response.status_code == 422
    assert "не найдена" in response.json()["detail"]


def test_predict_no_model(api_env_no_model):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 503
    assert "README" in response.json()["detail"]
