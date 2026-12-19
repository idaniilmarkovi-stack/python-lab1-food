"""Облегчённая модель для сервиса (лабораторная работа 4).

Запуск:  python -m src.service_model
Модель работы 3 использует признаки, которые человек в окне не введёт (частоты брендов). Здесь та же схема
(выборка, разбиение, Pipeline, подбор параметров) обучается на признаках, которые строятся из полей запроса /predict.
Для обеих задач (регрессия и классификация) считается выигрыш над baseline; в сервис уходит модель с большим выигрышем.
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from . import config as cfg
from . import features as feat
from . import models as M

SLUG = {"Линейная": "linear", "Деревья": "hgb"}
REG_GAIN = "доля убранной ошибки MAE"
CLF_GAIN = "доля убранной ошибки 1 - F1 macro"


def light_estimator(kind: str, x: pd.DataFrame):
    """Маленькая модель без подбора параметров (для тестов сервиса): та же предобработка, что у настоящей."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    import numpy as np
    if kind == "regression":
        return TransformedTargetRegressor(
            regressor=Pipeline([("prep", M.make_preprocessor(x)), ("model", Ridge())]),
            func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", M.make_preprocessor(x)), ("model", LogisticRegression(max_iter=500))])


def gains(t_reg: pd.DataFrame, t_clf: pd.DataFrame) -> dict:
    """Выигрыш лучшей модели над baseline на тесте, в долях убранной ошибки."""
    out = {}
    for kind, t, name in (("regression", t_reg, "регрессия"), ("classification", t_clf, "классификация")):
        base = float(t.loc[t["Модель"] == "Baseline", "Тест"].iloc[0])
        best = M.best_model(t, kind)
        value = float(t.loc[t["Модель"] == best, "Тест"].iloc[0])
        if kind == "regression":
            gain = (base - value) / base
        else:
            gain = ((1 - base) - (1 - value)) / (1 - base)
        out[kind] = {"name": name, "model": best, "baseline": base, "test": value, "gain": gain}
    return out


def train() -> dict:
    rows = M.load_rows()
    d = M.split(rows)
    cols = feat.SERVICE_FEATURES
    x_tr, x_te = d["X_train"][cols], d["X_test"][cols]
    t_reg, m_reg, _ = M.evaluate(M.regression_models(x_tr), x_tr, d["y_train"], x_te, d["y_test"], "regression")
    t_clf, m_clf, _ = M.evaluate(M.classification_models(x_tr), x_tr, d["c_train"], x_te, d["c_test"], "classification")
    g = gains(t_reg, t_clf)
    kind = max(g, key=lambda k: g[k]["gain"])
    model = (m_reg if kind == "regression" else m_clf)[g[kind]["model"]]
    thr = d["threshold"]
    meta = {
        "version": f"{kind}-{SLUG[g[kind]['model']]}-{datetime.now():%Y%m%d}",
        "kind": kind, "model": g[kind]["model"], "features": cols, "threshold": thr,
        "labels": [f"не выше {thr:g} г или мл", f"выше {thr:g} г или мл"],
        "sample": len(rows), "train": len(d["X_train"]), "test": len(d["X_test"]),
        "metrics": g, "metric_names": {"regression": f"MAE, г или мл; выигрыш - {REG_GAIN}",
                                       "classification": f"F1 macro; выигрыш - {CLF_GAIN}"},
        "reason": f"выигрыш над baseline у {g[kind]['name']}: {g[kind]['gain'] * 100:.1f} % против "
                  f"{g['classification' if kind == 'regression' else 'regression']['gain'] * 100:.1f} %",
    }
    lab3 = cfg.MODELS / "meta.json"
    if lab3.exists():
        m3 = json.loads(lab3.read_text(encoding="utf-8"))
        meta["lab3_full_model"] = {"regression": m3.get("regression"), "classification": m3.get("classification")}
    cfg.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg.SERVICE_MODEL)
    cfg.SERVICE_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return {"reg": t_reg, "clf": t_clf, "meta": meta}


def main() -> None:
    res = train()
    for key in ("reg", "clf"):
        print(res[key].drop(columns=["cv_mean", "cv_std"]).to_string(index=False))
    m = res["meta"]
    print(f"\nВ сервис уходит: {m['kind']} ({m['model']}); {m['reason']}")
    for kind, v in m["metrics"].items():
        print(f"  {v['name']}: baseline {v['baseline']:.3f}, модель {v['test']:.3f}, выигрыш {v['gain'] * 100:.1f} %")
    print("Записано:", Path(cfg.SERVICE_MODEL), "и", Path(cfg.SERVICE_META))


if __name__ == "__main__":
    main()
