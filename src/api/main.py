"""Приложение FastAPI. Маршрут только принимает запрос и возвращает ответ: расчёт лежит в service.py.

Запуск:  uvicorn src.api.main:app --reload     (страница с методами: http://127.0.0.1:8000/docs)
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from src.api import service
from src.api.schemas import FeatureImportance, GroupStats, Health, PredictIn, PredictOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

NO_FEATURES = "Витрина не загружена, см. README, раздел «Данные»"
NO_MODEL = "Модель не загружена, см. README, раздел «Данные»"
NO_IMPORTANCE = "Файл важности признаков не найден, см. README, раздел «Данные»"


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(title="Сервис набора USDA Branded Foods", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """В журнал идут только метод, путь, код ответа и время; тело запроса не пишется."""
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s, %.0f мс", request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)
    return response


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    """Трассировка остаётся в журнале сервиса, клиент получает короткий текст."""
    log.exception("Необработанная ошибка в %s %s", request.method, request.url.path)
    return JSONResponse({"detail": "Внутренняя ошибка сервиса"}, status_code=500)


@app.get("/health", response_model=Health)
def health():
    return service.health()


@app.get("/groups/{name:path}/stats", response_model=GroupStats)
def group_stats(name: str):
    if not service.features_ready():
        raise HTTPException(503, NO_FEATURES)
    try:
        return service.group_stats(name)
    except service.GroupNotFound as error:
        raise HTTPException(404, str(error)) from None


@app.get("/features/top", response_model=list[FeatureImportance])
def top_features(limit: int = Query(10, ge=1, le=50)):
    rows = service.top_features(limit)
    if rows is None:
        raise HTTPException(503, NO_IMPORTANCE)
    return rows


@app.post("/predict", response_model=PredictOut)
def predict(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(503, NO_MODEL)
    try:
        return service.predict(item)
    except service.GroupNotFound as error:
        raise HTTPException(422, str(error)) from None
