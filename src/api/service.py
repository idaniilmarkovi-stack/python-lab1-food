"""Расчёт сервиса: загрузка модели и витрины, статистика группы, топ признаков, предсказание.

Здесь нет ничего про HTTP: функции вызываются как обычные, поэтому их можно проверить без сервера.
Модель и витрина загружаются один раз (load) и хранятся в модуле.
"""
import difflib
import json
import logging
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src import features as feat
from src.api import config
from src.api.schemas import PredictIn

log = logging.getLogger("api.service")

TARGET, GROUP = feat.TARGET, "branded_food_category"
LOOKUP_COLS = ["category_freq", "group_med_text_len", "group_med_pkg_g"]
UNIT = "г или мл"


class GroupNotFound(LookupError):
    """Такой категории нет в витрине. В тексте - похожие названия, если они есть."""

    def __init__(self, name: str, similar: list[str]):
        text = f"Категория «{name}» не найдена"
        if similar:
            text += ". Похожие: " + ", ".join(similar)
        super().__init__(text)


@dataclass
class State:
    rows: int = 0                                   # строк в витрине
    names: dict = field(default_factory=dict)       # casefold-имя -> настоящее имя категории
    stats: dict = field(default_factory=dict)       # настоящее имя -> статистика цели
    lookup: dict = field(default_factory=dict)      # настоящее имя -> агрегаты категории
    model: object | None = None
    meta: dict = field(default_factory=dict)
    importance: list | None = None


STATE = State()


# ------------------------------------------------------------------ загрузка
def _num(value, digits: int):
    return None if pd.isna(value) else round(float(value), digits)


def _load_features(path) -> tuple[int, dict, dict, dict]:
    cols = [GROUP, TARGET] + LOOKUP_COLS
    df = pd.read_parquet(path, columns=cols)
    total = len(df)
    df = df[df[GROUP].notna()]
    target = df[TARGET].astype("float64")
    by_group = target.groupby(df[GROUP], observed=True)
    size, median, mean = by_group.size(), by_group.median(), by_group.mean()
    missing = target.isna().groupby(df[GROUP], observed=True).mean() * 100
    stats = {str(name): {"group": str(name), "records": int(size[name]),
                         "median": _num(median[name], 2), "mean": _num(mean[name], 2),
                         "missing_pct": round(float(missing[name]), 2)}
             for name in size.index}
    agg = df.groupby(GROUP, observed=True)[LOOKUP_COLS].first()
    lookup = {str(name): {c: (None if pd.isna(row[c]) else float(row[c])) for c in LOOKUP_COLS}
              for name, row in agg.iterrows()}
    names = {name.casefold(): name for name in stats}
    return total, names, stats, lookup


def load() -> None:
    """Читает витрину, модель, описание модели и важность признаков. Не падает, если файла нет:
    /health покажет, чего не хватает, а /predict ответит кодом 503."""
    paths = config.get_paths()
    state = State()
    if paths.features.exists():
        try:
            state.rows, state.names, state.stats, state.lookup = _load_features(paths.features)
            log.info("Витрина загружена: %d строк, %d категорий", state.rows, len(state.names))
        except Exception:
            log.exception("Не удалось прочитать витрину %s", paths.features)
    else:
        log.warning("Нет файла витрины: %s", paths.features)
    if paths.model.exists() and paths.meta.exists():
        try:
            state.model = joblib.load(paths.model)
            state.meta = json.loads(paths.meta.read_text(encoding="utf-8"))
            log.info("Модель загружена: %s", state.meta.get("version"))
        except Exception:
            state.model, state.meta = None, {}
            log.exception("Не удалось загрузить модель %s", paths.model)
    else:
        log.warning("Нет файла модели или её описания: %s, %s", paths.model, paths.meta)
    if paths.importance.exists():
        try:
            state.importance = json.loads(paths.importance.read_text(encoding="utf-8"))
        except Exception:
            log.exception("Не удалось прочитать %s", paths.importance)
    else:
        log.warning("Нет файла важности признаков: %s", paths.importance)
    global STATE
    STATE = state


# ------------------------------------------------------------------ состояние
def features_ready() -> bool:
    return STATE.rows > 0


def model_ready() -> bool:
    return STATE.model is not None and features_ready()


def health() -> dict:
    return {"status": "ok" if model_ready() else "degraded",
            "model_loaded": STATE.model is not None,
            "features_rows": STATE.rows,
            "model_version": STATE.meta.get("version") if STATE.model is not None else None}


# ------------------------------------------------------------------ методы
def find_group(name: str) -> str:
    """Настоящее имя категории по имени из запроса (регистр не важен)."""
    key = name.strip().casefold()
    if key in STATE.names:
        return STATE.names[key]
    close = difflib.get_close_matches(key, list(STATE.names), n=3, cutoff=0.6)
    raise GroupNotFound(name.strip(), [STATE.names[c] for c in close])


def group_stats(name: str) -> dict:
    return STATE.stats[find_group(name)]


def top_features(limit: int) -> list[dict] | None:
    """Первые limit строк файла важности (None, если файла нет). Если в файле меньше строк,
    возвращаются все."""
    if STATE.importance is None:
        return None
    return [{"feature": r["feature"], "importance": round(float(r["importance"]), 4)}
            for r in STATE.importance[:limit]]


def build_row(item: PredictIn, info: dict, meta: dict) -> pd.DataFrame:
    """Одна строка признаков для модели. Признаки текста и даты считают те же функции
    src/features.py, что собирали витрину; агрегаты категории берутся из витрины."""
    text = feat.text_features(pd.Series([item.ingredients]))
    day = pd.Series([pd.Timestamp(item.modified_date)])
    nat = pd.Series([pd.NaT], dtype=day.dtype)
    row = pd.concat([text, feat.date_features(day, nat, nat)], axis=1)
    pkg = pd.Series([np.nan if item.package_weight_g is None else item.package_weight_g],
                    dtype="float32")
    row["category_freq"] = info["category_freq"]
    row["group_med_text_len"] = info["group_med_text_len"]
    row["dev_text_len"] = row["text_len"] - info["group_med_text_len"]
    row["group_med_pkg_g"] = info["group_med_pkg_g"]
    row["dev_pkg_g"] = pkg - (np.nan if info["group_med_pkg_g"] is None else info["group_med_pkg_g"])
    row["package_weight_g"] = pkg
    row["has_package_weight"] = pkg.notna()
    row["data_source"] = item.data_source
    x = row[meta["features"]]
    dtypes = {c: t for c, t in meta["dtypes"].items() if t != "category"}
    x = x.astype(dtypes)
    if "data_source" in x.columns:
        x["data_source"] = pd.Categorical(x["data_source"], categories=meta["data_source_categories"])
    return x


def predict(item: PredictIn) -> dict:
    name = find_group(item.category)
    x = build_row(item, STATE.lookup[name], STATE.meta)
    value = float(STATE.model.predict(x)[0])
    return {"prediction": round(max(value, 0.0), 1), "unit": UNIT,
            "model_version": str(STATE.meta.get("version", "?"))}
