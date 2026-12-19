"""Облегчённая модель для сервиса (лабораторная работа 4).

Модель работы 3 (HistGradientBoostingRegressor) использует 29 признаков, часть из них человек в окне
не введёт: частоты владельца и названия бренда, разность дат. Поэтому для сервиса обучается та же
модель на признаках, которые считаются из пяти полей запроса /predict (категория, состав, масса
упаковки, дата изменения, источник). Строки, разбиение 80/20 и random_state те же, что в работе 3,
поэтому метрики двух моделей сравнимы.

Запуск:  python -m src.api.train_light
Читает data/processed/features.parquet, пишет в models/: api_regressor.joblib, api_meta.json,
api_importance.json. Старые файлы работы 3 (regressor.joblib, importance.json) не меняются.
"""
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as cfg
from src import features as feat
from src import models

RS, TARGET = cfg.RANDOM_STATE, feat.TARGET

# Признаки витрины, которые считаются из полей запроса /predict.
# Не вошли: brand_owner_freq, brand_name_freq (нужны названия бренда), avail_lag_days (нужна available_date).
LIGHT_FEATURES = [
    "category_freq", "data_source", "year", "month", "weekday", "is_weekend",
    "group_med_text_len", "dev_text_len", "group_med_pkg_g", "dev_pkg_g",
    "text_len", "avg_word_len", "upper_share", "first_ingredient_len", "n_parens", "n_percent",
    "n_entities", "has_sugar", "has_salt", "has_water", "has_milk", "has_flour", "has_oil",
    "has_organic", "package_weight_g", "has_package_weight",
]


def make_model(x: pd.DataFrame, max_iter: int = 200):
    """Та же схема, что у модели работы 3: Pipeline из предобработки и деревьев, цель через log1p."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    tree = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31,
                                         random_state=RS)
    pipe = Pipeline([("prep", models.make_preprocessor(x)), ("model", tree)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def full_model_metrics(meta_path: Path | None) -> dict | None:
    """MAE полной модели и baseline из models/meta.json работы 3 (если файл есть)."""
    if meta_path is None or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = {r["Модель"]: r["Тест"] for r in meta.get("regression", [])}
    best = meta.get("best_regression")
    if best not in rows or "Baseline" not in rows:
        return None
    return {"model": best, "test_mae": float(rows[best]), "baseline_mae": float(rows["Baseline"])}


def train(feat_df: pd.DataFrame, out_dir: Path, max_iter: int = 200, n_sample: int = cfg.MODEL_SAMPLE,
          n_importance: int = 20, full_meta: Path | None = cfg.MODELS / "meta.json") -> dict:
    """Обучает облегчённую модель и пишет три файла в out_dir. Возвращает описание модели."""
    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split

    rows = feat.modeling_rows(feat_df)
    rows = rows.sample(n=min(n_sample, len(rows)), random_state=RS).reset_index(drop=True)
    cols = [c for c in LIGHT_FEATURES if c in rows.columns]
    x = rows[cols].copy()
    # В запросе известна только масса в граммах, поэтому флаг считается по ней одной
    x["has_package_weight"] = x["package_weight_g"].notna()
    x["data_source"] = x["data_source"].astype("category")
    y = rows[TARGET].astype("float64")
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=cfg.TEST_SIZE, random_state=RS)

    baseline = DummyRegressor(strategy="median").fit(x_tr, y_tr)
    model = make_model(x_tr, max_iter).fit(x_tr, y_tr)
    pred = model.predict(x_te)
    imp = models.importance(model, x_te, y_te, "regression", n=n_importance)

    meta = {
        "version": f"hgb-light-{date.today():%Y-%m-%d}",
        "task": "regression",
        "features": cols,
        "dtypes": {c: str(x[c].dtype) for c in cols},
        "data_source_categories": [str(c) for c in x["data_source"].cat.categories],
        "sample": len(rows), "train": len(x_tr), "test": len(x_te),
        "test_mae": float(mean_absolute_error(y_te, pred)),
        "test_r2": float(r2_score(y_te, pred)),
        "baseline_mae": float(mean_absolute_error(y_te, baseline.predict(x_te))),
        "full_model": full_model_metrics(full_meta),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "api_regressor.joblib")
    (out_dir / "api_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    rows_imp = [{"feature": f, "importance": float(v)} for f, v in zip(imp["feature"], imp["importance"])]
    (out_dir / "api_importance.json").write_text(json.dumps(rows_imp, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    return meta


def main() -> None:
    feat_df = pd.read_parquet(cfg.FEATURES_PARQUET)
    meta = train(feat_df, cfg.MODELS)
    print(f"Облегчённая модель: {len(meta['features'])} признаков, обучение {meta['train']}, тест {meta['test']}")
    print(f"MAE на тесте:      {meta['test_mae']:.2f} г или мл (R2 {meta['test_r2']:.2f})")
    print(f"MAE baseline:      {meta['baseline_mae']:.2f}")
    full = meta["full_model"]
    if full:
        print(f"MAE полной модели: {full['test_mae']:.2f} ({full['model']}, работа 3)")
    else:
        print("Файл models/meta.json работы 3 не найден: метрику полной модели возьмите из отчёта (24,07).")
    print(f"Файлы записаны в {cfg.MODELS}")


if __name__ == "__main__":
    main()
