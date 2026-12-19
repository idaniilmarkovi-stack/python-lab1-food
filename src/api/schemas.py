"""Модели Pydantic: форма запросов и ответов сервиса.

Если запрос не подходит под схему, FastAPI сам вернёт код 422 со списком полей с ошибкой.
"""
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FIRST_DATE = date(2013, 1, 1)   # самая ранняя modified_date в наборе: 2013-06


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    features_rows: int
    model_version: str | None


class GroupStats(BaseModel):
    group: str
    records: int
    median: float | None
    mean: float | None
    missing_pct: float


class FeatureImportance(BaseModel):
    feature: str
    importance: float


class PredictIn(BaseModel):
    """Исходные поля записи (не готовые колонки витрины): признаки из них строит src/features.py."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: str = Field(min_length=1, max_length=200)
    ingredients: str = Field(min_length=1, max_length=5000)
    package_weight_g: float | None = Field(default=None, gt=0, le=100_000)
    modified_date: date
    data_source: Literal["LI", "GDSN", "NZGDSN"]

    @field_validator("modified_date")
    @classmethod
    def date_in_range(cls, value: date) -> date:
        if value < FIRST_DATE:
            raise ValueError("дата раньше 2013-01-01")
        if value > date.today():
            raise ValueError("дата в будущем")
        return value


class PredictOut(BaseModel):
    prediction: float
    unit: str
    model_version: str
