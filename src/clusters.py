"""Сегменты (лабораторная работа 3, часть 4): KMeans, DBSCAN, PCA, паспорт кластеров.

Цель в кластеризацию не входит: по ней сегменты только описываются. Считается на случайной выборке
cfg.CLUSTER_SAMPLE строк с зафиксированным random_state.
"""
import numpy as np
import pandas as pd

from . import config as cfg
from . import features as feat
from .reporting import save_fig

RS = cfg.RANDOM_STATE


def load_sample(n: int = cfg.CLUSTER_SAMPLE) -> pd.DataFrame:
    """Выборка из витрины (строки по правилам features.modeling_rows)."""
    rows = feat.modeling_rows(pd.read_parquet(cfg.FEATURES_PARQUET))
    return rows.sample(n=min(n, len(rows)), random_state=RS).reset_index(drop=True)


def numeric_columns(sample: pd.DataFrame) -> list[str]:
    """Числовые и логические признаки; категориальные (data_source) в кластеризацию не входят."""
    return [c for c in feat.feature_columns(sample) if not isinstance(sample[c].dtype, pd.CategoricalDtype)]


def standardize(sample: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Пропуски - медианой, затем StandardScaler: среднее 0, стандартное отклонение 1 по каждому столбцу."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    x = sample[cols].astype("float64")
    x = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(x), columns=cols, index=x.index)
    return pd.DataFrame(StandardScaler().fit_transform(x), columns=cols, index=x.index)


# ------------------------------------------------------------------ подбор k
def scan_k(x: pd.DataFrame, ks=range(2, 11), sil_sample: int = 10_000) -> pd.DataFrame:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=RS)
        labels = model.fit_predict(x)
        score = silhouette_score(x, labels, sample_size=min(sil_sample, len(x)), random_state=RS)
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(score)})
    return pd.DataFrame(rows)


def plot_elbow(scan: pd.DataFrame, name: str = "l3_10_elbow.png"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(scan["k"], scan["inertia"], marker="o", color="#4c78a8")
    axes[0].set_xlabel("Число кластеров k")
    axes[0].set_ylabel("Инерция")
    axes[0].set_title("Метод локтя")
    axes[1].plot(scan["k"], scan["silhouette"], marker="o", color="#54a24b")
    axes[1].set_xlabel("Число кластеров k")
    axes[1].set_ylabel("Силуэт")
    axes[1].set_title("Силуэт")
    return save_fig(fig, name), fig


def dbscan_search(x: pd.DataFrame, min_samples: int = 10, quantiles=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
                  max_noise: float = cfg.DBSCAN_MAX_NOISE, sil_sample: int = 10_000) -> tuple[pd.DataFrame, float]:
    """DBSCAN на сетке eps из квантилей расстояния до min_samples-го соседа.
    Выбирается наименьший eps, при котором доля шума не больше max_noise."""
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import NearestNeighbors
    dist = NearestNeighbors(n_neighbors=min_samples).fit(x).kneighbors(x)[0][:, -1]
    rows = []
    for q in quantiles:
        eps = float(np.quantile(dist, q))
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x)
        mask = labels != -1
        n_cl = len(set(labels[mask]))
        sil = np.nan
        if n_cl >= 2 and mask.sum() > n_cl:
            sil = float(silhouette_score(x[mask], labels[mask], sample_size=min(sil_sample, int(mask.sum())),
                                         random_state=RS))
        rows.append({"eps": eps, "clusters": n_cl, "noise_share": float((~mask).mean()), "silhouette": sil})
    t = pd.DataFrame(rows)
    ok = t[t["noise_share"] <= max_noise]
    chosen = float(ok["eps"].iloc[0]) if len(ok) else float(t["eps"].iloc[-1])
    return t, chosen


# ------------------------------------------------------------------ выбранное разбиение
def fit_kmeans(x: pd.DataFrame, k: int):
    from sklearn.cluster import KMeans
    model = KMeans(n_clusters=k, n_init=10, random_state=RS)
    return model.fit_predict(x), model


def plot_pca(x: pd.DataFrame, labels: np.ndarray, name: str = "l3_11_pca.png"):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=RS)
    z = pca.fit_transform(x)
    share = float(pca.explained_variance_ratio_.sum())
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(z[m, 0], z[m, 1], s=4, alpha=0.5, label=f"кластер {c}")
    ax.set_xlabel(f"Компонента 1 ({pca.explained_variance_ratio_[0] * 100:.1f} %)")
    ax.set_ylabel(f"Компонента 2 ({pca.explained_variance_ratio_[1] * 100:.1f} %)")
    ax.set_title(f"PCA: объяснено {share * 100:.1f} % дисперсии")
    ax.legend(markerscale=4)
    return save_fig(fig, name), fig, share


def passport(sample: pd.DataFrame, x: pd.DataFrame, labels: np.ndarray, centers: np.ndarray,
             names: dict | None = None, top: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Паспорт кластеров: размер, признаки с наибольшим отклонением (в стандартных отклонениях),
    медиана цели и записи, ближайшие к центру."""
    names = names or {}
    rows, near = [], []
    for c in sorted(set(labels)):
        m = labels == c
        z = x[m].mean()
        order = z.abs().sort_values(ascending=False).index[:top]
        desc = "; ".join(f"{f}: {'выше' if z[f] > 0 else 'ниже'} среднего ({z[f]:+.2f})" for f in order)
        rows.append({"Кластер": c, "Название": names.get(str(c), "(название вписывается после расчёта)"),
                     "Размер, %": round(100 * m.mean(), 1), "Отличительные признаки": desc,
                     "Медиана цели": float(sample.loc[m, feat.TARGET].median())})
        d = ((x[m].to_numpy() - centers[c]) ** 2).sum(axis=1)
        for i in np.argsort(d)[:3]:
            idx = x.index[m][i]
            near.append({"Кластер": c, "fdc_id": int(sample.loc[idx, feat.KEY]),
                         "Категория": str(sample.loc[idx, "branded_food_category"]),
                         "Цель": float(sample.loc[idx, feat.TARGET])})
    return pd.DataFrame(rows), pd.DataFrame(near)


def crosstab_group(sample: pd.DataFrame, labels: np.ndarray, top: int = 12) -> tuple[pd.DataFrame, float]:
    """Таблица сопряжённости «категория на кластер» для крупнейших категорий и V Крамера."""
    from scipy.stats import chi2_contingency
    g = sample["branded_food_category"].astype(object)
    keep = g.value_counts().head(top).index
    ct = pd.crosstab(g[g.isin(keep)], pd.Series(labels, index=sample.index)[g.isin(keep)])
    chi2 = chi2_contingency(ct.to_numpy())[0]
    v = float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))
    return ct, v
