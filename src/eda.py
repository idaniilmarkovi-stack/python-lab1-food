"""Разведочный анализ очищенного набора (лабораторная работа 2).

Здесь лежит весь повторно используемый расчёт; блокнот notebooks/03_eda.ipynb только вызывает функции.
Исходник - data/processed/clean.parquet из работы 1; файл не изменяется, маски аномалий живут в расчёте.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from . import io_utils as io

# ------------------------------------------------------------------ чтение
LAB1_FLAGS = ["serving_size_outlier_iqr", "serving_size_outlier_mad"]   # решение работы 1 (для сверки)


def load(path: Path = cfg.CLEAN_PARQUET) -> pd.DataFrame:
    """Читает только нужные столбцы: цель, дата, группа и флаги выбросов из работы 1."""
    cols = [cfg.EDA_TARGET, cfg.EDA_DATE, cfg.EDA_GROUP] + LAB1_FLAGS
    return io.read_parquet(path, columns=cols)


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> Path:
    """Сохраняет таблицу блокнота в results/eda/<name>.csv (для переноса в отчёт)."""
    cfg.EDA_RESULTS.mkdir(parents=True, exist_ok=True)
    path = cfg.EDA_RESULTS / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def save_json(obj: dict, name: str) -> Path:
    cfg.EDA_RESULTS.mkdir(parents=True, exist_ok=True)
    path = cfg.EDA_RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return path


# ------------------------------------------------------------------ 1. целевая переменная
def skew_direction(skew: float) -> str:
    """Название скошенности: вправо (длинный правый хвост), влево или симметрично."""
    if skew > 0.5:
        return "вправо"
    if skew < -0.5:
        return "влево"
    return "близка к симметричной"


def summarize_target(s: pd.Series) -> pd.DataFrame:
    """Сводка цели: наблюдения, пропуски, min, Q1, медиана, среднее, Q3, max, скошенность."""
    x = s.astype("float64")
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    skew = float(x.skew())
    rows = [
        ("Число наблюдений", int(x.notna().sum())),
        ("Число пропусков", int(x.isna().sum())),
        ("Минимум", float(x.min())),
        ("Первый квартиль", float(q1)),
        ("Медиана", float(med)),
        ("Среднее", float(x.mean())),
        ("Третий квартиль", float(q3)),
        ("Максимум", float(x.max())),
        ("Скошенность", skew),
    ]
    out = pd.DataFrame(rows, columns=["Показатель", "Значение"]).set_index("Показатель")
    out.attrs["direction"] = skew_direction(skew)
    return out


# ------------------------------------------------------------------ 2. динамика по датам
def period_series(df: pd.DataFrame, date: str = cfg.EDA_DATE, target: str = cfg.EDA_TARGET,
                  freq: str = cfg.EDA_PERIOD) -> pd.DataFrame:
    """Ряд по периодам с ПОЛНЫМ календарём от минимальной до максимальной даты.

    Пустой период остаётся в ряду: число записей 0, медиана и среднее цели пустые (NaN).
    """
    d = df.loc[df[date].notna(), [date, target]].copy()
    d["period"] = d[date].dt.to_period(freq)
    g = d.groupby("period")[target]
    out = pd.DataFrame({"n": g.size(), "median": g.median(), "mean": g.mean()})
    full = pd.period_range(d["period"].min(), d["period"].max(), freq=freq)
    out = out.reindex(full)
    out["n"] = out["n"].fillna(0).astype("int64")
    out.index.name = "period"
    return out


def pick_periods(ts: pd.DataFrame) -> pd.DataFrame:
    """Начало, середина и конец ряда + самые 'шумные' периоды для таблицы отчёта."""
    idx = [0, len(ts) // 2, len(ts) - 1]
    return ts.iloc[sorted(set(idx))]


# ------------------------------------------------------------------ 3. агрегаты и сводная таблица
def group_aggregates(df: pd.DataFrame, group: str = cfg.EDA_GROUP,
                     target: str = cfg.EDA_TARGET) -> pd.DataFrame:
    """По каждой группе: число записей, медиана, среднее цели и доля пропусков цели.

    Редкие категории здесь остаются отдельными строками (слияние - только для диаграммы).
    """
    d = df[[group, target]].dropna(subset=[group])
    g = d.groupby(group, observed=True)[target]
    out = pd.DataFrame({
        "n": g.size(),
        "median": g.median(),
        "mean": g.mean(),
        "missing_share": g.apply(lambda s: float(s.isna().mean())),
    })
    out.index = out.index.astype(str)
    return out.sort_values("n", ascending=False)


def aggregate_for_plot(df: pd.DataFrame, group: str = cfg.EDA_GROUP, target: str = cfg.EDA_TARGET,
                       share: float = cfg.RARE_SHARE):
    """Агрегат для столбчатой диаграммы: категории реже share сливаются в 'Прочие'.

    Медиана 'Прочих' считается по строкам этих категорий, а не по медианам групп.
    Возвращает (таблица, число слитых категорий, порог в строках).
    """
    d = df[[group, target]].dropna(subset=[group]).copy()
    d[group] = d[group].astype(str)
    counts = d[group].value_counts()
    threshold = share * len(d)
    rare = counts[counts < threshold].index
    d.loc[d[group].isin(rare), group] = "Прочие"
    g = d.groupby(group)[target]
    out = pd.DataFrame({"n": g.size(), "median": g.median(), "mean": g.mean()}).sort_values("n", ascending=False)
    return out, int(len(rare)), float(threshold)


def pivot_median(df: pd.DataFrame, group: str = cfg.EDA_GROUP, date: str = cfg.EDA_DATE,
                 target: str = cfg.EDA_TARGET, top: int = 12, freq: str = "Y") -> pd.DataFrame:
    """Сводная таблица: строки - группы (top крупнейших), столбцы - годы, ячейка - медиана цели.

    Пустая ячейка (NaN) означает, что в этой паре нет ни одного значения цели.
    """
    d = df[[group, date, target]].dropna(subset=[group, date, target]).copy()
    d[group] = d[group].astype(str)
    names = d[group].value_counts().head(top).index
    d = d[d[group].isin(names)]
    d["year"] = d[date].dt.to_period(freq).dt.year
    pv = d.pivot_table(index=group, columns="year", values=target, aggfunc="median")
    return pv.loc[[n for n in names if n in pv.index]]


# ------------------------------------------------------------------ 4. аномалии
def iqr_fences(s: pd.Series, k: float = cfg.IQR_K) -> tuple[float, float]:
    """Границы межквартильного правила: Q1 - k*IQR и Q3 + k*IQR."""
    x = s.astype("float64")
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def anomaly_iqr(s: pd.Series, k: float = cfg.IQR_K) -> tuple[pd.Series, int]:
    """Правило 1: значение вне границ Q1 - 1,5*IQR ... Q3 + 1,5*IQR. Маска той же длины, что и s."""
    lo, hi = iqr_fences(s, k)
    x = s.astype("float64")
    mask = ((x < lo) | (x > hi)).fillna(False)
    return mask, int(mask.sum())


def anomaly_z(s: pd.Series, limit: float = cfg.Z_LIMIT) -> tuple[pd.Series, int]:
    """Правило 2: модуль z-оценки больше limit (на сколько стандартных отклонений от среднего)."""
    x = s.astype("float64")
    z = (x - x.mean()) / x.std()
    mask = (z.abs() > limit).fillna(False)
    return mask, int(mask.sum())


def compare_rules(m1: pd.Series, m2: pd.Series, total: int) -> pd.DataFrame:
    """Таблица сопоставления двух правил: число, доля, совпадение; строка 'Пересечение'."""
    both = int((m1 & m2).sum())
    rows = [
        ("Межквартильный размах", int(m1.sum()), both),
        ("Z-оценка (|z| > %g)" % cfg.Z_LIMIT, int(m2.sum()), both),
        ("Пересечение", both, None),
    ]
    out = pd.DataFrame(rows, columns=["Правило", "Число отмеченных", "Совпало со вторым"]).set_index("Правило")
    out.insert(1, "Доля, %", (out["Число отмеченных"] / total * 100).round(3))
    return out


def compare_with_lab1(df: pd.DataFrame, mask: pd.Series) -> dict:
    """Сверка маски с флагами работы 1 (IQR и MAD по отдельным единицам)."""
    res = {"маска_отмечено": int(mask.sum())}
    for flag in LAB1_FLAGS:
        f = df[flag].fillna(False).astype(bool)
        res[flag] = int(f.sum())
        res[flag + "_пересечение"] = int((f & mask).sum())
    return res


# ------------------------------------------------------------------ 5. цикл Python и numpy
def mean_loop(values):
    """Среднее циклом Python; пропуск (NaN) не равен себе и пропускается."""
    total = 0.0
    count = 0
    for value in values:
        if value == value:
            total += float(value)
            count += 1
    return total / count


def mean_numpy(values):
    array = np.asarray(values, dtype="float64")
    return float(np.nanmean(array))


def median_seconds(func, values, repeats: int = 3) -> float:
    """Один прогон разогрева (не учитывается), затем repeats повторов; результат - медиана времени."""
    func(values)
    marks = []
    for _ in range(repeats):
        started = time.perf_counter()
        func(values)
        marks.append(time.perf_counter() - started)
    marks.sort()
    return marks[len(marks) // 2]


def bench_mean(s: pd.Series) -> dict:
    """Метрика - среднее цели. Сначала сверка результатов, затем замер времени."""
    values = s.dropna().to_numpy(dtype="float64")
    r_loop, r_np = mean_loop(values), mean_numpy(values)
    if not math.isclose(r_loop, r_np, rel_tol=1e-9):
        raise AssertionError(f"результаты расходятся: цикл {r_loop!r}, numpy {r_np!r}")
    t_loop = median_seconds(mean_loop, values)
    t_np = median_seconds(mean_numpy, values)
    return {"n_values": int(len(values)), "mean_loop": r_loop, "mean_numpy": r_np,
            "t_loop_s": t_loop, "t_numpy_s": t_np, "ratio": t_loop / t_np}


def versions() -> dict:
    import platform

    import matplotlib
    return {"python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "matplotlib": matplotlib.__version__}


# ------------------------------------------------------------------ 6. рисунки
UNIT = "Размер порции, г или мл"


def _save(fig, name: str) -> Path:
    cfg.PLOTS.mkdir(parents=True, exist_ok=True)
    path = cfg.PLOTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def plot_hist(s: pd.Series, name: str = "01_hist.png"):
    """Рисунок 1. Гистограмма цели; показан диапазон до 99-го процентиля (хвост назван в заголовке)."""
    import matplotlib.pyplot as plt
    x = s.dropna().astype("float64")
    cut = float(x.quantile(0.99))
    shown = x[x <= cut]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(shown, bins=40, color="#4c78a8")
    ax.axvline(x.median(), color="#e45756", ls="--", label=f"медиана {x.median():.1f}")
    ax.axvline(x.mean(), color="#f58518", ls="-", label=f"среднее {x.mean():.1f}")
    ax.set_xlabel(UNIT)
    ax.set_ylabel("Число записей")
    ax.set_title(f"Распределение размера порции\n(до 99-го процентиля, {cut:.0f}; скрыто {int((x > cut).sum())} записей)")
    ax.legend()
    _save(fig, name)
    return fig


def plot_groups(df: pd.DataFrame, group: str = cfg.EDA_GROUP, target: str = cfg.EDA_TARGET,
                top: int = 10, name: str = "02_groups.png"):
    """Рисунок 2. Цель в разрезе групп: ящики для top крупнейших категорий (без выбросов на ящике)."""
    import matplotlib.pyplot as plt
    d = df[[group, target]].dropna().copy()
    d[group] = d[group].astype(str)
    names = d[group].value_counts().head(top).index
    order = d[d[group].isin(names)].groupby(group)[target].median().sort_values().index
    data = [d.loc[d[group] == n, target].to_numpy() for n in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, vert=False, showfliers=False)
    ax.set_yticklabels([n[:38] for n in order])
    ax.set_xlabel(UNIT)
    ax.set_ylabel("Категория продукта")
    ax.set_title(f"Размер порции по {top} крупнейшим категориям\n(ящики без выбросов)")
    _save(fig, name)
    return fig


def plot_series(ts: pd.DataFrame, name: str = "03_series.png"):
    """Рисунок 3. Ряд по месяцам: число записей (внизу нули пустых периодов) и медиана цели."""
    import matplotlib.pyplot as plt
    x = ts.index.to_timestamp()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.bar(x, ts["n"], width=20, color="#4c78a8")
    a1.set_ylabel("Число записей")
    a1.set_title("Записи по месяцу изменения: число и медиана размера порции")
    a2.plot(x, ts["median"], marker="o", ms=3, color="#e45756")
    a2.set_ylabel(UNIT.replace("Размер порции", "Медиана порции"))
    a2.set_xlabel("Месяц изменения записи")
    _save(fig, name)
    return fig


def plot_group_bar(agg: pd.DataFrame, share: float = cfg.RARE_SHARE, name: str = "04_group_bar.png"):
    """Рисунок 4. Столбчатая диаграмма медианы по группам; редкие категории слиты в 'Прочие'."""
    import matplotlib.pyplot as plt
    a = agg.sort_values("median")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(a) + 1.5)))
    colors = ["#bab0ac" if i == "Прочие" else "#4c78a8" for i in a.index]
    ax.barh([str(i)[:40] for i in a.index], a["median"], color=colors)
    ax.set_xlabel(UNIT.replace("Размер порции", "Медиана порции"))
    ax.set_ylabel("Категория продукта")
    ax.set_title(f"Медиана порции по категориям\n(категории реже {share:.0%} записей слиты в «Прочие»)")
    _save(fig, name)
    return fig


def plot_heatmap(pv: pd.DataFrame, name: str = "05_heatmap.png"):
    """Рисунок 5. Тепловая карта сводной таблицы; пустая ячейка (нет значений) остаётся белой."""
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("white")
    arr = np.ma.masked_invalid(pv.to_numpy(dtype="float64"))
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(arr, aspect="auto", cmap=cmap)
    ax.set_xticks(range(pv.shape[1]), [str(c) for c in pv.columns])
    ax.set_yticks(range(pv.shape[0]), [str(i)[:38] for i in pv.index])
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.iat[i, j]
            if v == v:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Год изменения записи")
    ax.set_ylabel("Категория продукта")
    ax.set_title("Медиана размера порции: категория × год\n(пустая ячейка - нет значений)")
    fig.colorbar(im, ax=ax, label=UNIT.replace("Размер порции", "Медиана порции"))
    _save(fig, name)
    return fig


def plot_anomalies(s: pd.Series, m_iqr: pd.Series, m_z: pd.Series, name: str = "06_anomalies.png"):
    """Рисунок 6. Распределение цели с отметкой аномалий: синие столбцы - значения без отметки, красные - отмеченные правилом 1.

    Горизонтальная ось обрезана по 99,9-му процентилю: значения выше показаны в последнем столбце.
    Граница правила 2 рисуется, только если она попадает в этот диапазон; иначе она названа в легенде.
    """
    import matplotlib.pyplot as plt
    x = s.astype("float64")
    ok = x.notna()
    top = float(x[ok].quantile(0.999))
    _, hi = iqr_fences(s)
    z_edge = float(x.mean() + cfg.Z_LIMIT * x.std())
    bins = np.linspace(0, top, 60)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist([x[ok & ~m_iqr].clip(upper=top), x[ok & m_iqr].clip(upper=top)], bins=bins, stacked=True,
            color=["#4c78a8", "#e45756"],
            label=["не отмечены правилом 1", f"отмечены правилом 1 (межквартильный размах): {int(m_iqr.sum()):,}".replace(",", " ")])
    ax.axvline(hi, color="#e45756", ls="--", label=f"граница правила 1: {hi:.0f}")
    z_label = f"правило 2 (|z| > {cfg.Z_LIMIT:g}): граница {z_edge:,.0f}, отмечено {int(m_z.sum())}".replace(",", " ")
    if z_edge <= top:
        ax.axvline(z_edge, color="black", ls=":", label=z_label)
    else:
        ax.plot([], [], " ", label=z_label + " (правее рисунка)")
    ax.set_xlim(0, top)
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 60)     # запас сверху под легенду
    ax.set_xlabel(f"{UNIT} (до 99,9-го процентиля, {top:.0f}; выше - в последнем столбце)")
    ax.set_ylabel("Число записей (логарифмическая шкала)")
    ax.set_title("Аномалии размера порции: два правила")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, name)
    return fig
