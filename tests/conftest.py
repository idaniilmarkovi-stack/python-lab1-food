"""Общие фикстуры тестов. Тесты не читают большой набор и не требуют запущенного сервиса:
фикстура api_env строит витрину на 90 строк, обучает на ней маленькую модель и передаёт пути
сервису через переменные окружения."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import features
from src.api import train_light

KNOWN = "Candy"
UNKNOWN = "Несуществующая категория"
WORDS = ["sugar", "salt", "water", "milk", "flour", "palm oil", "cocoa", "lecithin", "vanilla",
         "citric acid", "corn syrup", "natural flavor"]


def make_clean(n: int = 90, seed: int = 0) -> pd.DataFrame:
    """Маленький аналог clean.parquet: три категории с разной типичной порцией."""
    rng = np.random.RandomState(seed)
    base = {"Candy": 30.0, "Cheese": 28.0, "Ice Cream & Frozen Yogurt": 85.0}
    cats = np.array(list(base) * (n // 3))
    target = np.array([base[c] for c in cats]) + rng.normal(0, 3, len(cats))
    target[[0, 3]] = np.nan                                  # две записи без цели (Candy)
    dates = pd.Timestamp("2017-06-01") + pd.to_timedelta(rng.randint(0, 2500, len(cats)), unit="D")
    weight = rng.choice([100.0, 250.0, 500.0, np.nan], len(cats))
    text = [", ".join(rng.choice(WORDS, rng.randint(2, 8), replace=False)).upper() for _ in cats]
    return pd.DataFrame({
        "fdc_id": np.arange(len(cats)), "serving_size_std": target, "is_latest_version": True,
        "branded_food_category": cats,
        "brand_owner": rng.choice(["A", "B", "C", "D"], len(cats)),
        "brand_name": rng.choice(["x", "y", "z"], len(cats)),
        "data_source": rng.choice(["LI", "GDSN", "NZGDSN"], len(cats)),
        "market_country": "United States", "preparation_state_code": None,
        "modified_date": dates, "available_date": dates + pd.Timedelta(days=5),
        "discontinued_date": pd.NaT, "package_weight_g": weight, "package_weight_ml": np.nan,
        "gtin_format_ok": True, "ingredients": text,
    })


def build_env(tmp_path, monkeypatch, with_model: bool = True):
    feat = features.build_features(make_clean())
    models_dir = tmp_path / "models"
    features_path = tmp_path / "features.parquet"
    feat.to_parquet(features_path, index=False)
    train_light.train(feat, models_dir, max_iter=20, full_meta=None)
    if not with_model:
        (models_dir / "api_regressor.joblib").unlink()
    monkeypatch.setenv("API_FEATURES", str(features_path))
    monkeypatch.setenv("API_MODEL", str(models_dir / "api_regressor.joblib"))
    monkeypatch.setenv("API_META", str(models_dir / "api_meta.json"))
    monkeypatch.setenv("API_IMPORTANCE", str(models_dir / "api_importance.json"))
    return SimpleNamespace(known=KNOWN, unknown=UNKNOWN, rows=len(feat))


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    return build_env(tmp_path, monkeypatch)


@pytest.fixture
def api_env_no_model(tmp_path, monkeypatch):
    return build_env(tmp_path, monkeypatch, with_model=False)
