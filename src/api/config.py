"""Пути сервиса. Читаются из переменных окружения при каждом вызове, а не при импорте:
так тесты подставляют свои маленькие файлы, не трогая код.

Переменные окружения (все необязательные):
  API_FEATURES    - витрина признаков        (по умолчанию data/processed/features.parquet)
  API_MODEL       - модель для сервиса       (по умолчанию models/api_regressor.joblib)
  API_IMPORTANCE  - важность признаков       (по умолчанию models/api_importance.json)
  API_META        - описание модели          (по умолчанию models/api_meta.json)
"""
import os
from dataclasses import dataclass
from pathlib import Path

from src import config as project


@dataclass(frozen=True)
class Paths:
    features: Path
    model: Path
    importance: Path
    meta: Path


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def get_paths() -> Paths:
    return Paths(
        features=_path("API_FEATURES", project.FEATURES_PARQUET),
        model=_path("API_MODEL", project.MODELS / "api_regressor.joblib"),
        importance=_path("API_IMPORTANCE", project.MODELS / "api_importance.json"),
        meta=_path("API_META", project.MODELS / "api_meta.json"),
    )
