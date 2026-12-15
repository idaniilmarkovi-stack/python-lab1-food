"""Статистика (лабораторная работа 3, часть 1): распределение, бутстрап, гипотезы, корреляции, парадокс Симпсона.

Исходник - data/processed/clean.parquet из работы 1. Блокнот notebooks/04_stats.ipynb вызывает функции отсюда.
"""
import numpy as np
import pandas as pd

from . import config as cfg
from . import features as feat
from . import io_utils as io
from .reporting import save_fig

TARGET, GROUP, DATE = cfg.EDA_TARGET, cfg.EDA_GROUP, cfg.EDA_DATE
UNIT = "Размер порции, г или мл"


# ------------------------------------------------------------------ чтение
def load() -> pd.DataFrame:
    """Цель, группа, дата, масса упаковки и состав (нужен для двух производных признаков)."""
    cols = [TARGET, GROUP, DATE, "package_weight_g", "package_weight_ml", cfg.TEXT_COL]
    return io.read_parquet(cfg.CLEAN_PARQUET, columns=cols)


# ------------------------------------------------------------------ 1. распределение и бутстрап
def target_summary(y: pd.Series, n_boot: int = cfg.N_BOOT, seed: int = cfg.RANDOM_STATE) -> dict:
    """Среднее, медиана, асимметрия до и после log1p, бутстрап-интервал медианы."""
    x = y.dropna().astype("float64")
    if (x < 0).any():
        raise ValueError("log1p определён для неотрицательной цели")
    lo, hi = bootstrap_median(x.to_numpy(), n_boot=n_boot, seed=seed)
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(x.median()),
            "skew": float(x.skew()), "skew_log1p": float(np.log1p(x).skew()),
            "ci_low": float(lo), "ci_high": float(hi), "n_boot": int(n_boot)}


def bootstrap_median(values, n_boot: int = cfg.N_BOOT, seed: int = cfg.RANDOM_STATE) -> np.ndarray:
    """95-процентный интервал медианы: перцентили 2,5 и 97,5 медиан n_boot выборок с возвращением."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype="float64")
    values = values[~np.isnan(values)]
    medians = np.empty(n_boot)
    for i in range(n_boot):
        medians[i] = np.median(rng.choice(values, size=len(values)))
    return np.percentile(medians, [2.5, 97.5])


def bootstrap_median_diff(a, b, n_boot: int = cfg.N_BOOT, seed: int = cfg.RANDOM_STATE) -> np.ndarray:
    """95-процентный интервал разности медиан (a минус b); выборки берутся отдельно из каждой группы."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = np.median(rng.choice(a, size=len(a))) - np.median(rng.choice(b, size=len(b)))
    return np.percentile(diffs, [2.5, 97.5])


def plot_hist_two(y: pd.Series, summary: dict, name: str = "l3_01_hist_log.png"):
    """Гистограмма цели в обычном и логарифмическом масштабе на одном рисунке (две панели)."""
    import matplotlib.pyplot as plt
    x = y.dropna().astype("float64")
    cut = float(x.quantile(0.99))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(x[x <= cut], bins=40, color="#4c78a8")
    axes[0].axvline(summary["median"], color="#e45756", ls="--", label=f"медиана {summary['median']:.1f}")
    axes[0].axvline(summary["mean"], color="#f58518", label=f"среднее {summary['mean']:.1f}")
    axes[0].set_title(f"Обычный масштаб (до 99-го процентиля, {cut:.0f})\nасимметрия {summary['skew']:.1f}")
    axes[0].set_xlabel(UNIT)
    axes[0].set_ylabel("Число записей")
    axes[0].legend()
    axes[1].hist(np.log1p(x), bins=60, color="#54a24b")
    axes[1].set_title(f"После log1p, весь диапазон\nасимметрия {summary['skew_log1p']:.2f}")
    axes[1].set_xlabel("log(1 + размер порции)")
    return save_fig(fig, name), fig


# ------------------------------------------------------------------ 2. гипотезы
def _group_values(df: pd.DataFrame, name: str) -> pd.Series:
    part = df.loc[df[GROUP].astype(object) == name, TARGET].dropna().astype("float64")
    if part.empty:
        raise KeyError(f"В столбце {GROUP} нет значения {name!r}: проверь написание в config.py")
    return part


def verdict(p: float, effect: float, limit: float, ci: tuple | None = None, unit: str = "") -> str:
    """Вывод по гипотезе: значимость и важность - два разных вопроса."""
    sig = p < cfg.ALPHA
    big = abs(effect) >= limit
    if sig and big:
        return "H0 отвергнута; различие важно для предметной области"
    if sig:
        return f"H0 отвергнута, но различие меньше порога {limit:g}{unit}: статистически есть, практически мало"
    return "H0 не отвергнута"


def hypothesis_1(df: pd.DataFrame, n_boot: int = cfg.N_BOOT) -> dict:
    """Манн-Уитни: размер порции в двух категориях. Эффект - разность медиан с бутстрап-интервалом."""
    from scipy.stats import mannwhitneyu
    a, b = (_group_values(df, g) for g in cfg.H1_GROUPS)
    res = mannwhitneyu(a, b, alternative="two-sided")
    lo, hi = bootstrap_median_diff(a, b, n_boot=n_boot)
    diff = float(a.median() - b.median())
    return {"group_a": cfg.H1_GROUPS[0], "group_b": cfg.H1_GROUPS[1], "n_a": len(a), "n_b": len(b),
            "median_a": float(a.median()), "median_b": float(b.median()), "diff": diff,
            "ci_low": float(lo), "ci_high": float(hi), "u": float(res.statistic), "p": float(res.pvalue),
            "p_a_greater": float(res.statistic / (len(a) * len(b))),
            "verdict": verdict(res.pvalue, diff, cfg.H1_LIMIT, unit=" г/мл")}


def hypothesis_2(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Краскел-Уоллис по нескольким категориям; затем попарные тесты Манна-Уитни с поправкой Холма."""
    from scipy.stats import kruskal, mannwhitneyu
    from statsmodels.stats.multitest import multipletests
    groups = {g: _group_values(df, g) for g in cfg.H2_GROUPS}
    kw = kruskal(*groups.values())
    names = list(groups)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    raw = [mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pairs]
    reject, adjusted, _, _ = multipletests(raw, method="holm")
    table = pd.DataFrame({
        "A": [a for a, _ in pairs], "B": [b for _, b in pairs],
        "median_A": [groups[a].median() for a, _ in pairs], "median_B": [groups[b].median() for _, b in pairs],
        "p_raw": raw, "p_holm": adjusted, "significant": reject})
    table["median_diff"] = table["median_A"] - table["median_B"]
    table["relevant"] = table["median_diff"].abs() >= cfg.H2_LIMIT
    meds = {g: float(v.median()) for g, v in groups.items()}
    hi, lo = max(meds, key=meds.get), min(meds, key=meds.get)
    summary = {"statistic": float(kw.statistic), "p": float(kw.pvalue), "n_groups": len(groups),
               "n_pairs": len(pairs), "n_significant": int(reject.sum()),
               "n_significant_and_relevant": int((table["significant"] & table["relevant"]).sum()),
               "medians": meds, "spread": meds[hi] - meds[lo], "highest": hi, "lowest": lo,
               "verdict": verdict(kw.pvalue, meds[hi] - meds[lo], cfg.H2_LIMIT, unit=" г/мл")}
    return summary, table


def hypothesis_3(df: pd.DataFrame) -> dict:
    """z-тест двух долей: доля записей категории с порцией не меньше H3_LIMIT до и после H3_DATE."""
    from statsmodels.stats.proportion import proportions_ztest
    part = df.loc[df[GROUP].astype(object) == cfg.H3_GROUP, [TARGET, DATE]].dropna()
    if part.empty:
        raise KeyError(f"В столбце {GROUP} нет значения {cfg.H3_GROUP!r}")
    after = part[DATE] >= pd.Timestamp(cfg.H3_DATE)
    big = part[TARGET] >= cfg.H3_LIMIT
    n = [int(after.sum()), int((~after).sum())]
    x = [int((big & after).sum()), int((big & ~after).sum())]
    stat, p = proportions_ztest(x, n)
    p1, p0 = x[0] / n[0], x[1] / n[1]
    se = np.sqrt(p1 * (1 - p1) / n[0] + p0 * (1 - p0) / n[1])
    diff_pp = (p1 - p0) * 100
    return {"group": cfg.H3_GROUP, "date": cfg.H3_DATE, "limit": cfg.H3_LIMIT,
            "n_after": n[0], "n_before": n[1], "share_after": p1, "share_before": p0,
            "diff_pp": float(diff_pp), "ci_low_pp": float((p1 - p0 - 1.96 * se) * 100),
            "ci_high_pp": float((p1 - p0 + 1.96 * se) * 100), "z": float(stat), "p": float(p),
            "verdict": verdict(p, diff_pp, cfg.H3_LIMIT_PP, unit=" п.п.")}


# ------------------------------------------------------------------ 3. корреляции
def numeric_frame(df: pd.DataFrame, n: int = cfg.CORR_SAMPLE, seed: int = cfg.RANDOM_STATE) -> pd.DataFrame:
    """Числовые столбцы набора и несколько производных; случайная выборка n строк для скорости."""
    part = df.sample(n=min(n, len(df)), random_state=seed)
    t = feat.normalize_text(part[cfg.TEXT_COL])
    out = pd.DataFrame({
        TARGET: part[TARGET].astype("float64"),
        "package_weight_g": part["package_weight_g"].astype("float64"),
        "package_weight_ml": part["package_weight_ml"].astype("float64"),
        "text_len": t.str.len().astype("float64"),
        "n_commas": t.str.count(",").astype("float64"),
        "days_since_start": (part[DATE] - df[DATE].min()).dt.days.astype("float64"),
    })
    freq = df[GROUP].astype(object).value_counts(normalize=True)
    out["category_share"] = part[GROUP].astype(object).map(freq).astype("float64")
    return out


def correlation_gap(num: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Матрицы Пирсона и Спирмена, их разность и пара с наибольшим расхождением."""
    pear = num.corr(method="pearson")
    spear = num.corr(method="spearman")
    gap = pear - spear
    best, cols = (None, 0.0), list(num.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = gap.loc[a, b]
            if pd.notna(v) and abs(v) > abs(best[1]):
                best = ((a, b), float(v))
    (a, b), v = best
    return pear, spear, gap, {"pair": [a, b], "pearson": float(pear.loc[a, b]),
                              "spearman": float(spear.loc[a, b]), "gap": v}


def plot_corr_gap(gap: pd.DataFrame, name: str = "l3_02_corr_gap.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6.5))
    lim = max(0.05, float(np.nanmax(np.abs(gap.to_numpy()))))
    im = ax.imshow(gap.to_numpy(), cmap="coolwarm", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(gap)), gap.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(gap)), gap.index)
    for i in range(len(gap)):
        for j in range(len(gap)):
            v = gap.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Пирсон минус Спирмен")
    ax.set_title("Разность матриц корреляции")
    return save_fig(fig, name), fig


# ------------------------------------------------------------------ 4. парадокс Симпсона
def simpson_table(df: pd.DataFrame, flag: str = cfg.SIMPSON_FLAG, top: int = cfg.TOP_GROUPS) -> tuple[pd.DataFrame, dict]:
    """Разность медиан цели (с флагом минус без) во всём наборе и внутри крупнейших категорий."""
    word = flag.removeprefix("has_")
    d = df[[TARGET, GROUP, cfg.TEXT_COL]].dropna(subset=[TARGET]).copy()
    d["flag"] = feat.word_flag(feat.normalize_text(d[cfg.TEXT_COL]), word)
    d[GROUP] = d[GROUP].astype(object)
    names = d[GROUP].value_counts().head(top).index
    d = d[d[GROUP].isin(names)]
    overall = d.groupby("flag")[TARGET].median()
    inside = d.groupby([GROUP, "flag"])[TARGET].median().unstack()
    counts = d.groupby([GROUP, "flag"]).size().unstack(fill_value=0)
    tab = pd.DataFrame({"n_with": counts.get(True), "n_without": counts.get(False),
                        "median_with": inside.get(True), "median_without": inside.get(False)})
    tab["diff"] = tab["median_with"] - tab["median_without"]
    tab = tab.sort_values("diff")
    total = float(overall.get(True, np.nan) - overall.get(False, np.nan))
    sign = np.sign(total)
    summary = {"flag": flag, "overall_with": float(overall.get(True, np.nan)),
               "overall_without": float(overall.get(False, np.nan)), "overall_diff": total,
               "n_groups": int(tab["diff"].notna().sum()),
               "n_opposite": int((np.sign(tab["diff"]) == -sign).sum()) if sign != 0 else 0,
               "n_zero": int((tab["diff"] == 0).sum()),
               "paradox": bool(sign != 0 and (np.sign(tab["diff"].dropna()) == -sign).mean() > 0.5)}
    return tab, summary


def plot_simpson(tab: pd.DataFrame, summary: dict, name: str = "l3_03_simpson.png"):
    import matplotlib.pyplot as plt
    t = tab.dropna(subset=["diff"])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#e45756" if v < 0 else "#54a24b" for v in t["diff"]]
    ax.barh([str(i)[:42] for i in t.index], t["diff"], color=colors)
    ax.axvline(summary["overall_diff"], color="black", ls="--",
               label=f"весь набор: {summary['overall_diff']:+.1f}")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel(f"Разность медиан порции: со словом «{summary['flag'].removeprefix('has_')}» минус без, г или мл")
    ax.set_title("Связь по категориям и во всём наборе")
    ax.legend()
    return save_fig(fig, name), fig
