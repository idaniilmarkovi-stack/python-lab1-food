"""Временной ряд (лабораторная работа 3, часть 2): сглаживание, декомпозиция, переломы, наивный прогноз.

Ряд - число записей по месяцам modified_date (как в работе 2). Пустые месяцы остаются в ряду с нулём.
"""
import numpy as np
import pandas as pd

from . import config as cfg
from . import io_utils as io
from .reporting import save_fig

DATE, GROUP = cfg.EDA_DATE, cfg.EDA_GROUP
FREQ = "MS"                          # начало месяца


def load() -> pd.DataFrame:
    return io.read_parquet(cfg.CLEAN_PARQUET, columns=[DATE, GROUP])


# ------------------------------------------------------------------ построение ряда
def build_series(df: pd.DataFrame, date: str = DATE, freq: str = FREQ) -> pd.Series:
    """Число записей за период; период без записей получает 0 и из ряда не пропадает."""
    counts = df.dropna(subset=[date]).set_index(date).resample(freq).size()
    return counts.rename("records")


def analysis_window(series: pd.Series, season: int = cfg.SERIES_SEASON) -> tuple[pd.Series, dict]:
    """Окно расчёта: начало - сразу после последнего пустого периода, неполный последний месяц отбрасывается.

    Последний период считается неполным, если в нём записей меньше десятой части медианы предыдущих
    `season` периодов: так выгрузка, оборванная посреди месяца, не выглядит как падение."""
    s = series.copy()
    info = {"periods_total": int(len(s)), "periods_empty": int((s == 0).sum()),
            "start_full": str(s.index[0].date()), "end_full": str(s.index[-1].date())}
    dropped_last = None
    ref = s.iloc[-season - 1:-1].median() if len(s) > season else np.nan
    if len(s) > season and s.iloc[-1] < 0.1 * ref:
        dropped_last = (str(s.index[-1].date()), int(s.iloc[-1]))
        s = s.iloc[:-1]
    empty = s.index[s == 0]
    if len(empty):
        s = s[s.index > empty[-1]]
    info.update({"dropped_last": dropped_last, "start": str(s.index[0].date()), "end": str(s.index[-1].date()),
                 "periods_window": int(len(s))})
    return s, info


def smooth(series: pd.Series, window: int = cfg.SERIES_WINDOW, alpha: float = cfg.SERIES_EWM_ALPHA) -> pd.DataFrame:
    return pd.DataFrame({"series": series,
                         "rolling_mean": series.rolling(window, center=True).mean(),
                         "rolling_median": series.rolling(window, center=True).median(),
                         "ewm": series.ewm(alpha=alpha).mean()})


def plot_smooth(sm: pd.DataFrame, name: str = "l3_04_smooth.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(sm.index, sm["series"], color="#9aa0a6", lw=1, marker="o", ms=3, label="число записей")
    ax.plot(sm.index, sm["rolling_mean"], color="#e45756", label="скользящее среднее")
    ax.plot(sm.index, sm["ewm"], color="#4c78a8", label="экспоненциальное сглаживание")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xlabel("Месяц изменения записи")
    ax.set_ylabel("Записей за месяц (шкала symlog)")
    ax.set_title("Ряд и сглаживание")
    ax.legend()
    return save_fig(fig, name), fig


# ------------------------------------------------------------------ декомпозиция, выбросы, переломы
def decompose(series: pd.Series, season: int = cfg.SERIES_SEASON):
    """Аддитивная декомпозиция; ряд короче двух сезонов не раскладывается (возвращается None)."""
    if len(series) < 2 * season:
        return None
    from statsmodels.tsa.seasonal import seasonal_decompose
    return seasonal_decompose(series, model="additive", period=season)


def residual_outliers(resid: pd.Series, k: float = 3.0) -> tuple[pd.Series, float]:
    """Периоды, у которых остаток отстоит от медианы остатков больше чем на k робастных отклонений."""
    resid = resid.dropna()
    spread = 1.4826 * (resid - resid.median()).abs().median()
    return resid[(resid - resid.median()).abs() > k * spread], float(spread)


def break_candidates(series: pd.Series, w: int = cfg.BREAK_WINDOW, top: int = 3) -> pd.DataFrame:
    """Для каждого периода: среднее за w периодов после минус среднее за w периодов до (сам период - в «после»).
    Кандидаты - наибольшие по модулю разности, не ближе w периодов друг к другу."""
    v = series.to_numpy(dtype="float64")
    rows = []
    for i in range(w, len(v) - w + 1):
        rows.append((series.index[i], v[i - w:i].mean(), v[i:i + w].mean()))
    t = pd.DataFrame(rows, columns=["period", "before", "after"]).set_index("period")
    t["diff"] = t["after"] - t["before"]
    chosen, pos = [], {p: k for k, p in enumerate(t.index)}
    for p in t["diff"].abs().sort_values(ascending=False).index:
        if all(abs(pos[p] - pos[q]) >= w for q in chosen):
            chosen.append(p)
        if len(chosen) == top:
            break
    return t.loc[chosen]


def acf_table(series: pd.Series, max_lag: int) -> pd.DataFrame:
    """Автокорреляция ряда без тренда (разности соседних периодов) на лагах 1..max_lag."""
    d = series.diff().dropna()
    vals = [d.autocorr(lag) for lag in range(1, max_lag + 1)]
    return pd.DataFrame({"lag": range(1, max_lag + 1), "acf": vals,
                         "band": 1.96 / np.sqrt(len(d))})


def plot_decomposition(series: pd.Series, parts, name: str = "l3_05_decomposition.png"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    for ax, (title, s) in zip(axes, [("Ряд", series),
                                     ("Тренд", parts.trend), ("Сезонность", parts.seasonal),
                                     ("Остаток", parts.resid)]):
        if s is not None:
            ax.plot(s.index, s.to_numpy(), color="#4c78a8")
        ax.set_ylabel(title)
    axes[-1].set_xlabel("Месяц")
    fig.suptitle("Декомпозиция ряда (аддитивная модель)")
    return save_fig(fig, name), fig


def plot_acf(table: pd.DataFrame, season: int, name: str = "l3_06_acf.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(table["lag"], table["acf"], color="#4c78a8")
    band = float(table["band"].iloc[0])
    ax.axhline(band, color="#e45756", ls="--", lw=1)
    ax.axhline(-band, color="#e45756", ls="--", lw=1, label="граница значимости 95 %")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(season, color="grey", ls=":", label=f"сезонный лаг {season}")
    ax.set_xlabel("Лаг, месяцев")
    ax.set_ylabel("Автокорреляция")
    ax.set_title("Автокорреляция разностей ряда")
    ax.legend()
    return save_fig(fig, name), fig


# ------------------------------------------------------------------ группы: индексы
def group_series(df: pd.DataFrame, groups, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Число записей по месяцам для каждой группы на заданном окне периодов."""
    out = {}
    for g in groups:
        part = df.loc[df[GROUP].astype(object) == g]
        if part.empty:
            raise KeyError(f"В столбце {GROUP} нет значения {g!r}: проверь config.INDEX_GROUPS")
        out[g] = build_series(part).reindex(index, fill_value=0)
    return pd.DataFrame(out)


def to_index(s: pd.Series, base_n: int = 4) -> pd.Series:
    """Индекс: значение делится на среднее первых base_n периодов и умножается на 100.
    Если среднее равно нулю, берутся первые base_n ненулевых периода."""
    base = s.iloc[:base_n].mean()
    if base == 0:
        base = s[s > 0].iloc[:base_n].mean()
    return s / base * 100


def plot_indices(idx: pd.DataFrame, name: str = "l3_07_indices.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for c in idx.columns:
        ax.plot(idx.index, idx[c], label=c[:30], lw=1.3)
    ax.axhline(100, color="black", lw=0.8, ls=":")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xlabel("Месяц")
    ax.set_ylabel("Индекс (среднее первых 4 месяцев = 100, шкала symlog)")
    ax.set_title("Число записей по категориям, приведённое к индексу")
    ax.legend(fontsize=8)
    return save_fig(fig, name), fig


# ------------------------------------------------------------------ наивный прогноз
def naive_forecasts(series: pd.Series, h: int, season: int, k: int = cfg.SERIES_K):
    """Хвост из h последних периодов и три правила, которые видят только начало ряда."""
    train, tail = series[:-h], series[-h:]
    last = np.repeat(train.iloc[-1], h)
    seasonal = train.iloc[-season:].to_numpy()[:h]
    mean_k = np.repeat(train.iloc[-k:].mean(), h)
    return tail, {"last": last, "seasonal": seasonal, "mean_k": mean_k}


def mae(fact, pred) -> float:
    return float(np.mean(np.abs(np.asarray(fact, dtype="float64") - np.asarray(pred, dtype="float64"))))


def mape(fact, pred) -> float | None:
    """MAPE, %; при нулях в хвосте не считается (деление на ноль)."""
    f = np.asarray(fact, dtype="float64")
    if (f == 0).any():
        return None
    return float(np.mean(np.abs(f - np.asarray(pred, dtype="float64")) / np.abs(f)) * 100)


NAMES = {"last": "Последнее значение", "seasonal": "Сезонный наивный прогноз", "mean_k": "Среднее за k периодов"}


def forecast_table(series: pd.Series, h: int = cfg.SERIES_TAIL, season: int = cfg.SERIES_SEASON,
                   k: int = cfg.SERIES_K) -> tuple[pd.DataFrame, pd.Series, dict]:
    if h > season:
        raise ValueError("h не должна превышать период сезонности")
    tail, preds = naive_forecasts(series, h, season, k)
    rows = [{"Правило": NAMES[n], "MAE": mae(tail, p), "MAPE, %": mape(tail, p)} for n, p in preds.items()]
    return pd.DataFrame(rows), tail, preds


def plot_forecast(series: pd.Series, tail: pd.Series, preds: dict, name: str = "l3_08_forecast.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    train = series[:-len(tail)]
    ax.plot(train.index[-24:], train.iloc[-24:], color="#9aa0a6", label="начало ряда (обучение)")
    ax.plot(tail.index, tail, color="black", marker="o", label="отложенный хвост (факт)")
    for (key, p), c in zip(preds.items(), ["#e45756", "#4c78a8", "#54a24b"]):
        ax.plot(tail.index, p, color=c, marker="s", ms=4, ls="--", label=NAMES[key])
    ax.set_xlabel("Месяц")
    ax.set_ylabel("Записей за месяц")
    ax.set_title("Наивные прогнозы на отложенном хвосте")
    ax.legend(fontsize=8)
    return save_fig(fig, name), fig
