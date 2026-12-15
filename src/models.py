"""Модели (лабораторная работа 3, часть 5): регрессия, классификация, переобучение, важность признаков.

Запуск:  python -m src.models
Читает data/processed/features.parquet, пишет models/regressor.joblib, models/classifier.joblib,
models/importance.json (топ-10 признаков регрессии) и models/importance_classifier.json.

Строки: последние версии товаров с правдоподобной целью (features.modeling_rows), затем случайная
выборка cfg.MODEL_SAMPLE строк с random_state. Разбиение на обучение и тест 80 на 20 - случайное:
запись описывает товар, а не момент времени, и модель не предсказывает будущее.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from . import features as feat
from .reporting import save_fig

RS, TARGET = cfg.RANDOM_STATE, feat.TARGET


# ------------------------------------------------------------------ данные
def load_rows(n: int = cfg.MODEL_SAMPLE) -> pd.DataFrame:
    rows = feat.modeling_rows(pd.read_parquet(cfg.FEATURES_PARQUET))
    return rows.sample(n=min(n, len(rows)), random_state=RS).reset_index(drop=True)


def split(rows: pd.DataFrame) -> dict:
    """Разбиение 80/20 и две цели: число (регрессия) и флаг «порция выше медианы обучающей части»."""
    from sklearn.model_selection import train_test_split
    cols = feat.feature_columns(rows)
    leak = sorted(set(cols) & set(cfg.LEAKAGE))
    if leak:
        raise ValueError(f"В признаках остались колонки с утечкой: {leak}")
    tr, te = train_test_split(rows, test_size=cfg.TEST_SIZE, random_state=RS)
    threshold = float(tr[TARGET].median())                 # порог считается только по обучающей части
    return {"X_train": tr[cols], "X_test": te[cols], "y_train": tr[TARGET].astype("float64"),
            "y_test": te[TARGET].astype("float64"), "threshold": threshold,
            "c_train": (tr[TARGET] > threshold).astype(int), "c_test": (te[TARGET] > threshold).astype(int),
            "cols": cols}


# ------------------------------------------------------------------ Pipeline
def make_preprocessor(x: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    cat = [c for c in x.columns if isinstance(x[c].dtype, pd.CategoricalDtype)]
    flags = [c for c in x.columns if x[c].dtype == bool]
    num = [c for c in x.columns if c not in cat + flags]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("flag", "passthrough", flags),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat),
    ])


def regression_models(x: pd.DataFrame) -> dict:
    """Baseline, линейная модель и деревья. Цель логарифмируется (log1p) внутри модели, ошибка считается
    в исходных единицах: хвост цели иначе определяет обучение."""
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    def wrap(model):
        return TransformedTargetRegressor(regressor=Pipeline([("prep", make_preprocessor(x)), ("model", model)]),
                                          func=np.log1p, inverse_func=np.expm1)
    return {
        "Baseline": (DummyRegressor(strategy="median"), None),
        "Линейная": (wrap(Ridge()), {"regressor__model__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "Деревья": (wrap(HistGradientBoostingRegressor(max_iter=200, random_state=RS)),
                    {"regressor__model__learning_rate": [0.05, 0.1],
                     "regressor__model__max_leaf_nodes": [15, 31]}),
    }


def classification_models(x: pd.DataFrame) -> dict:
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    def wrap(model):
        return Pipeline([("prep", make_preprocessor(x)), ("model", model)])
    return {
        "Baseline": (DummyClassifier(strategy="most_frequent"), None),
        "Линейная": (wrap(LogisticRegression(max_iter=2000)), {"model__C": [0.1, 1.0, 10.0]}),
        "Деревья": (wrap(HistGradientBoostingClassifier(max_iter=200, random_state=RS)),
                    {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]}),
    }


# ------------------------------------------------------------------ обучение и сравнение
def evaluate(models: dict, x_tr, y_tr, x_te, y_te, task: str) -> tuple[pd.DataFrame, dict, dict]:
    """Кросс-валидация на обучающей части (параметры подбираются только ею), затем один замер на тесте.
    Возвращает таблицу, обученные модели и дополнительные метрики."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                                 mean_squared_error, r2_score)
    from sklearn.model_selection import GridSearchCV, cross_val_score
    reg = task == "regression"
    scoring = "neg_mean_absolute_error" if reg else "f1_macro"
    sign = -1.0 if reg else 1.0
    rows, fitted, extra = [], {}, {}
    for name, (model, grid) in models.items():
        if grid:
            gs = GridSearchCV(model, grid, cv=cfg.CV_FOLDS, scoring=scoring, n_jobs=-1)
            gs.fit(x_tr, y_tr)
            best = gs.best_estimator_
            mean = sign * gs.best_score_
            std = float(gs.cv_results_["std_test_score"][gs.best_index_])
            params = gs.best_params_
        else:
            scores = cross_val_score(model, x_tr, y_tr, cv=cfg.CV_FOLDS, scoring=scoring)
            best = model.fit(x_tr, y_tr)
            mean, std, params = sign * scores.mean(), float(scores.std()), {}
        pred = best.predict(x_te)
        if reg:
            test = float(mean_absolute_error(y_te, pred))
            extra[name] = {"rmse": float(np.sqrt(mean_squared_error(y_te, pred))), "r2": float(r2_score(y_te, pred)),
                           "params": params}
        else:
            test = float(f1_score(y_te, pred, average="macro"))
            extra[name] = {"accuracy": float(accuracy_score(y_te, pred)), "params": params,
                           "confusion": confusion_matrix(y_te, pred).tolist()}
        rows.append({"Задача": "Регрессия" if reg else "Классификация", "Модель": name,
                     "cv_mean": float(mean), "cv_std": float(std), "Тест": test})
        fitted[name] = best
    t = pd.DataFrame(rows)
    t["Кросс-валидация, среднее ± разброс"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(t["cv_mean"], t["cv_std"])]
    return t, fitted, extra


def best_model(table: pd.DataFrame, task: str) -> str:
    """Лучшая из двух настоящих моделей по кросс-валидации (тест для выбора не используется)."""
    real = table[table["Модель"] != "Baseline"]
    idx = real["cv_mean"].idxmin() if task == "regression" else real["cv_mean"].idxmax()
    return str(real.loc[idx, "Модель"])


def leakage_warning(table: pd.DataFrame, extra: dict, task: str) -> str | None:
    """Подозрительно высокая метрика указывает на утечку."""
    for name, e in extra.items():
        if task == "regression" and e["r2"] > 0.95:
            return f"R² = {e['r2']:.3f} у модели «{name}»: проверь утечку"
        if task != "regression" and e["accuracy"] > 0.99:
            return f"accuracy = {e['accuracy']:.3f} у модели «{name}»: проверь утечку"
    return None


# ------------------------------------------------------------------ переобучение дерева
def depth_curve(x_tr, y_tr, x_te, y_te, depths=cfg.DEPTHS) -> pd.DataFrame:
    """Дерево решений разной глубины: MAE на обучающей и тестовой части (исходные единицы)."""
    from sklearn.metrics import mean_absolute_error
    from sklearn.tree import DecisionTreeRegressor
    prep = make_preprocessor(x_tr)
    a, b = prep.fit_transform(x_tr), prep.transform(x_te)
    rows = []
    for d in depths:
        tree = DecisionTreeRegressor(max_depth=d, random_state=RS).fit(a, y_tr)
        rows.append({"Глубина дерева": "без ограничения" if d is None else d,
                     "Обучающая часть": float(mean_absolute_error(y_tr, tree.predict(a))),
                     "Тестовая часть": float(mean_absolute_error(y_te, tree.predict(b)))})
    return pd.DataFrame(rows)


def plot_depth(curve: pd.DataFrame, name: str = "l3_12_overfit.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = curve["Глубина дерева"].astype(str)
    ax.plot(labels, curve["Обучающая часть"], marker="o", color="#4c78a8", label="обучающая часть")
    ax.plot(labels, curve["Тестовая часть"], marker="o", color="#e45756", label="тестовая часть")
    ax.set_xlabel("Глубина дерева решений")
    ax.set_ylabel("MAE, г или мл")
    ax.set_title("Переобучение дерева")
    ax.legend()
    return save_fig(fig, name), fig


# ------------------------------------------------------------------ важность и сохранение
def importance(model, x_te, y_te, task: str, n: int = 10) -> pd.DataFrame:
    """Перестановочная важность на тестовой части; топ-n признаков."""
    from sklearn.inspection import permutation_importance
    scoring = "neg_mean_absolute_error" if task == "regression" else "f1_macro"
    res = permutation_importance(model, x_te, y_te, n_repeats=5, random_state=RS, scoring=scoring, n_jobs=-1)
    t = pd.DataFrame({"feature": x_te.columns, "importance": res.importances_mean, "std": res.importances_std})
    return t.sort_values("importance", ascending=False).head(n).reset_index(drop=True)


def plot_importance(imp: pd.DataFrame, title: str, name: str):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8))
    t = imp.iloc[::-1]
    ax.barh(t["feature"], t["importance"], xerr=t["std"], color="#4c78a8")
    ax.set_xlabel("Падение качества при перемешивании признака")
    ax.set_title(title)
    return save_fig(fig, name), fig


def save_models(reg_model, clf_model, imp_reg: pd.DataFrame, imp_clf: pd.DataFrame, meta: dict) -> list[Path]:
    cfg.MODELS.mkdir(parents=True, exist_ok=True)
    out = []
    joblib.dump(reg_model, cfg.MODELS / "regressor.joblib")
    joblib.dump(clf_model, cfg.MODELS / "classifier.joblib")
    for name, imp in (("importance.json", imp_reg), ("importance_classifier.json", imp_clf)):
        rows = [{"feature": f, "importance": float(v)} for f, v in zip(imp["feature"], imp["importance"])]
        (cfg.MODELS / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        out.append(cfg.MODELS / name)
    (cfg.MODELS / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float),
                                          encoding="utf-8")
    return out + [cfg.MODELS / "regressor.joblib", cfg.MODELS / "classifier.joblib", cfg.MODELS / "meta.json"]


def run_all() -> dict:
    """Весь расчёт частей 5-6 без рисунков; используется командой python -m src.models."""
    rows = load_rows()
    d = split(rows)
    t_reg, m_reg, e_reg = evaluate(regression_models(d["X_train"]), d["X_train"], d["y_train"],
                                   d["X_test"], d["y_test"], "regression")
    t_clf, m_clf, e_clf = evaluate(classification_models(d["X_train"]), d["X_train"], d["c_train"],
                                   d["X_test"], d["c_test"], "classification")
    b_reg, b_clf = best_model(t_reg, "regression"), best_model(t_clf, "classification")
    imp_reg = importance(m_reg[b_reg], d["X_test"], d["y_test"], "regression")
    imp_clf = importance(m_clf[b_clf], d["X_test"], d["c_test"], "classification")
    meta = {"sample": len(rows), "train": len(d["X_train"]), "test": len(d["X_test"]),
            "features": d["cols"], "threshold_g_ml": d["threshold"],
            "best_regression": b_reg, "best_classification": b_clf,
            "regression": t_reg.drop(columns=["Кросс-валидация, среднее ± разброс"]).to_dict("records"),
            "classification": t_clf.drop(columns=["Кросс-валидация, среднее ± разброс"]).to_dict("records")}
    files = save_models(m_reg[b_reg], m_clf[b_clf], imp_reg, imp_clf, meta)
    return {"reg": t_reg, "clf": t_clf, "imp_reg": imp_reg, "imp_clf": imp_clf, "files": files,
            "warn": [leakage_warning(t_reg, e_reg, "regression"), leakage_warning(t_clf, e_clf, "classification")]}


def main() -> None:
    res = run_all()
    print(res["reg"].drop(columns=["cv_mean", "cv_std"]).to_string(index=False))
    print(res["clf"].drop(columns=["cv_mean", "cv_std"]).to_string(index=False))
    for w in res["warn"]:
        if w:
            print("ВНИМАНИЕ:", w)
    print("Записано:", ", ".join(p.name for p in res["files"]), "в", cfg.MODELS)


if __name__ == "__main__":
    main()
