"""Признаки (лабораторная работа 3, часть 3): текст, таблица, отбор и витрина.

Запуск:  python -m src.features
Читает data/processed/clean.parquet, пишет data/processed/features.parquet и FEATURES.md.
Цель (serving_size_std) в расчёт признаков не входит: ни одной агрегации по цели здесь нет.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg

KEY, TARGET = "fdc_id", cfg.EDA_TARGET
SERVICE = ["is_latest_version", "branded_food_category"]     # служебные колонки, в модель не идут

# ------------------------------------------------------------------ текст
PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s?%")                 # доля в составе: «2%», «0,5 %»
ECODE = re.compile(r"\be\d{3}[a-z]?\b")                      # код добавки: E150, E330
VITAMIN = re.compile(r"\bvitamin\s+[a-z]\d*\b")              # «vitamin c», «vitamin b12»
ALLERGEN = re.compile(r"\bcontains\s*:")                     # блок «CONTAINS: MILK, SOY»
TOKEN = re.compile(r"[a-z]+")
STOP = {"and", "the", "of", "or", "with", "from", "for", "less", "than", "contains", "contain", "may",
        "added", "to", "in", "as", "an", "are", "its", "per", "one", "two", "ingredients", "ingredient",
        "made", "and/or", "can", "also", "all", "not", "by", "on", "at", "is", "that", "which"}


def normalize_text(s: pd.Series) -> pd.Series:
    """Нижний регистр, ё -> е, пустое вместо пропуска (знаки препинания остаются для регулярных выражений)."""
    return s.fillna("").astype(str).str.lower().str.replace("ё", "е", regex=False)


def tokens(text: str) -> list[str]:
    """Токены: слова из латиницы длиннее двух букв без стоп-слов."""
    return [w for w in TOKEN.findall(text) if len(w) > 2 and w not in STOP]


def word_flag(text: pd.Series, word: str) -> pd.Series:
    """Флаг: слово встречается в тексте (целое слово, текст уже в нижнем регистре)."""
    return text.str.contains(rf"\b{re.escape(word)}\b", regex=True).fillna(False).astype(bool)


def text_features(text: pd.Series) -> pd.DataFrame:
    """Признаки текста состава: длины, число сущностей, флаги характерных слов."""
    raw = text.fillna("").astype(str)
    t = normalize_text(text)
    out = pd.DataFrame(index=t.index)
    out["text_len"] = t.str.len().astype("int32")
    out["n_words"] = t.str.count(r"\b[a-z]{3,}\b").astype("int32")
    out["avg_word_len"] = (out["text_len"] / out["n_words"].where(out["n_words"] > 0)).astype("float32")
    out["upper_share"] = (raw.str.count(r"[A-Z]") / out["text_len"].where(out["text_len"] > 0)).astype("float32")
    out["first_ingredient_len"] = t.str.extract(r"^([^,]*)", expand=False).str.len().astype("int16")
    out["no_ingredients"] = (out["text_len"] == 0)
    out["n_commas"] = t.str.count(",").astype("int16")
    out["n_parens"] = t.str.count(r"\(").astype("int16")
    n_pct = t.str.count(PERCENT.pattern)
    out["n_percent"] = n_pct.astype("int16")
    out["n_entities"] = (n_pct + t.str.count(ECODE.pattern) + t.str.count(VITAMIN.pattern)).astype("int16")
    out["has_allergen_block"] = t.str.contains(ALLERGEN.pattern, regex=True).fillna(False).astype(bool)
    for w in cfg.WORD_FLAGS:
        out[f"has_{w}"] = word_flag(t, w)
    return out


# ------------------------------------------------------------------ частотный анализ текста
def word_counts(texts, top: int = 30) -> tuple[Counter, Counter]:
    """Частотный словарь и биграммы по набору текстов (стоп-слова убраны до подсчёта)."""
    freq, pairs = Counter(), Counter()
    for text in texts:
        words = tokens(text)
        freq.update(words)
        pairs.update(zip(words, words[1:]))
    return freq, pairs


def top_table(freq: Counter, pairs: Counter, n: int = 30) -> pd.DataFrame:
    w = freq.most_common(n)
    b = pairs.most_common(n)
    return pd.DataFrame({"Ранг": range(1, n + 1),
                         "Слово": [x for x, _ in w], "Частота": [c for _, c in w],
                         "Биграмма": [" ".join(x) for x, _ in b], "Частота_биграммы": [c for _, c in b]})


def lexicon_share(text: pd.Series, period: pd.Series, words) -> pd.DataFrame:
    """Доля записей периода, в которых слово встречается (текст уже нормализован)."""
    res = {w: word_flag(text, w).groupby(period).mean() for w in words}
    return pd.DataFrame(res)


def tfidf_by_group(text: pd.Series, groups: pd.Series, names, top: int = 5,
                   max_features: int = 3000, min_df: int = 30) -> pd.DataFrame:
    """Слова, характерные для группы: средний TF-IDF внутри группы минус средний по набору."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(token_pattern=r"[a-z]{3,}", stop_words=sorted(STOP), max_features=max_features,
                          min_df=min_df, dtype=np.float32)
    x = vec.fit_transform(text)
    vocab = np.array(vec.get_feature_names_out())
    overall = np.asarray(x.mean(axis=0)).ravel()
    rows = []
    for name in names:
        mask = (groups == name).to_numpy()
        if mask.sum() == 0:
            continue
        inside = np.asarray(x[mask].mean(axis=0)).ravel()
        order = np.argsort(-(inside - overall))[:top]
        for rank, j in enumerate(order, 1):
            rows.append({"Группа": name, "Ранг": rank, "Слово": vocab[j],
                         "TF-IDF в группе": round(float(inside[j]), 4),
                         "TF-IDF по набору": round(float(overall[j]), 4)})
    return pd.DataFrame(rows)


def plot_lexicon(share: pd.DataFrame, name: str = "09_lexicon.png"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in share.columns:
        ax.plot(share.index, share[c] * 100, marker="o", label=c)
    ax.set_xlabel("Год изменения записи")
    ax.set_ylabel("Доля записей со словом, %")
    ax.set_title("Слова в составе по годам")
    ax.legend(ncol=2, fontsize=8)
    return _save(fig, name), fig


def _save(fig, name: str) -> Path:
    cfg.PLOTS.mkdir(parents=True, exist_ok=True)
    path = cfg.PLOTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


# ------------------------------------------------------------------ табличные признаки
def _freq(s: pd.Series) -> pd.Series:
    """Частотное кодирование: доля записей с этим значением; пропуск получает 0."""
    s = s.astype("object")
    share = s.value_counts(normalize=True)
    return s.map(share).fillna(0.0).astype("float32")


def _int_or_float(s: pd.Series, dtype: str) -> pd.Series:
    return s.astype(dtype) if not s.isna().any() else s.astype("float32")


def date_features(d: pd.Series, available: pd.Series, discontinued: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    out["year"] = _int_or_float(d.dt.year, "int16")
    out["month"] = _int_or_float(d.dt.month, "int8")
    out["weekday"] = _int_or_float(d.dt.dayofweek, "int8")
    out["is_weekend"] = (d.dt.dayofweek >= 5).fillna(False).astype(bool)
    out["days_since_start"] = _int_or_float((d - d.min()).dt.days, "int32")
    out["avail_lag_days"] = (available - d).dt.days.astype("float32")
    out["has_discontinued"] = discontinued.notna().astype(bool)
    return out


def group_features(group: pd.Series, text_len: pd.Series, pkg_g: pd.Series) -> pd.DataFrame:
    """Агрегаты по группе. Агрегатов цели здесь нет: они дали бы утечку."""
    g = group.astype("object")
    out = pd.DataFrame(index=group.index)
    out["group_n"] = g.map(g.value_counts()).fillna(0).astype("int32")
    med_len = text_len.groupby(g).transform("median")
    out["group_med_text_len"] = med_len.astype("float32")
    out["dev_text_len"] = (text_len - med_len).astype("float32")
    med_pkg = pkg_g.groupby(g).transform("median")
    out["group_med_pkg_g"] = med_pkg.astype("float32")
    out["dev_pkg_g"] = (pkg_g - med_pkg).astype("float32")
    return out


# Каталог колонок: источник, способ расчёта, подаётся ли в модель (для FEATURES.md и таблицы 7)
SOURCES = ["Категории", "Дата", "Агрегаты по группе", "Текст", "Исходные числовые"]
CATALOG = {
    "brand_owner_freq": ("Категории", "доля записей с этим владельцем бренда (0 для пропуска)"),
    "brand_name_freq": ("Категории", "доля записей с этим названием бренда (0 для пропуска)"),
    "category_freq": ("Категории", "доля записей этой категории продукта (0 для пропуска)"),
    "data_source": ("Категории", "источник записи (GDSN, LI и др.), малое число значений, остаётся категорией"),
    "market_country": ("Категории", "страна рынка, малое число значений, остаётся категорией"),
    "preparation_state_code": ("Категории", "код состояния приготовления, малое число значений"),
    "year": ("Дата", "год modified_date"),
    "month": ("Дата", "месяц modified_date"),
    "weekday": ("Дата", "день недели modified_date, 0 = понедельник"),
    "is_weekend": ("Дата", "изменение записано в субботу или воскресенье"),
    "days_since_start": ("Дата", "дней от самой ранней modified_date набора"),
    "avail_lag_days": ("Дата", "available_date минус modified_date, дней"),
    "has_discontinued": ("Дата", "у записи есть discontinued_date"),
    "group_n": ("Агрегаты по группе", "число записей в категории"),
    "group_med_text_len": ("Агрегаты по группе", "медиана text_len внутри категории"),
    "dev_text_len": ("Агрегаты по группе", "text_len записи минус медиана категории"),
    "group_med_pkg_g": ("Агрегаты по группе", "медиана package_weight_g внутри категории"),
    "dev_pkg_g": ("Агрегаты по группе", "package_weight_g записи минус медиана категории"),
    "text_len": ("Текст", "число символов в ingredients"),
    "n_words": ("Текст", "число слов из трёх и более латинских букв"),
    "n_commas": ("Текст", "число запятых (грубо: число ингредиентов)"),
    "avg_word_len": ("Текст", "text_len, делённое на n_words (пропуск, если слов нет)"),
    "upper_share": ("Текст", "доля заглавных букв в исходном написании состава"),
    "first_ingredient_len": ("Текст", "число символов до первой запятой (длина первого ингредиента)"),
    "no_ingredients": ("Текст", "состав не указан"),
    "n_parens": ("Текст", "число открывающих скобок (вложенные составы)"),
    "n_percent": ("Текст", "число долей вида «2%»"),
    "n_entities": ("Текст", "доли + коды добавок E100 + «vitamin X»"),
    "has_allergen_block": ("Текст", "в составе есть блок «CONTAINS:»"),
    **{f"has_{w}": ("Текст", f"слово «{w}» есть в составе") for w in cfg.WORD_FLAGS},
    "package_weight_g": ("Исходные числовые", "масса упаковки в граммах из работы 1 (пропуск остаётся пропуском)"),
    "package_weight_ml": ("Исходные числовые", "объём упаковки в мл из работы 1 (пропуск остаётся пропуском)"),
    "has_package_weight": ("Исходные числовые", "известна масса или объём упаковки"),
    "gtin_format_ok": ("Исходные числовые", "штрихкод из 14 цифр (флаг работы 1)"),
}

CLEAN_COLUMNS = [KEY, TARGET, "is_latest_version", "branded_food_category", "brand_owner", "brand_name",
                 "data_source", "market_country", "preparation_state_code", "modified_date",
                 "available_date", "discontinued_date", "package_weight_g", "package_weight_ml",
                 "gtin_format_ok", cfg.TEXT_COL]


def build_features(df: pd.DataFrame, chunk: int = 250_000) -> pd.DataFrame:
    """Все кандидаты в признаки (до отбора). Текст обрабатывается порциями: экономия памяти."""
    parts = [text_features(df[cfg.TEXT_COL].iloc[i:i + chunk]) for i in range(0, len(df), chunk)]
    txt = pd.concat(parts)
    out = pd.DataFrame({KEY: df[KEY].to_numpy(), TARGET: df[TARGET].to_numpy(),
                        "is_latest_version": df["is_latest_version"].to_numpy(),
                        "branded_food_category": df["branded_food_category"].to_numpy()}, index=df.index)
    cat = pd.DataFrame(index=df.index)
    cat["brand_owner_freq"] = _freq(df["brand_owner"])
    cat["brand_name_freq"] = _freq(df["brand_name"])
    cat["category_freq"] = _freq(df["branded_food_category"])
    for c in ("data_source", "market_country", "preparation_state_code"):
        cat[c] = df[c].astype("object").where(df[c].notna(), "missing").astype("category")
    dates = date_features(df["modified_date"], df["available_date"], df["discontinued_date"])
    pkg_g = df["package_weight_g"].astype("float32")
    grp = group_features(df["branded_food_category"], txt["text_len"], pkg_g)
    orig = pd.DataFrame({"package_weight_g": pkg_g, "package_weight_ml": df["package_weight_ml"].astype("float32"),
                         "has_package_weight": (pkg_g.notna() | df["package_weight_ml"].notna()).astype(bool),
                         "gtin_format_ok": df["gtin_format_ok"].astype(bool)}, index=df.index)
    full = pd.concat([out, cat, dates, grp, txt, orig], axis=1)
    return full[[KEY, TARGET] + SERVICE[:2] + [c for c in CATALOG if c in full.columns]]


def select_features(x: pd.DataFrame, const_share: float = cfg.CONST_SHARE,
                    corr_limit: float = cfg.CORR_LIMIT) -> tuple[list[str], dict[str, str]]:
    """Отбор: убрать почти постоянные столбцы и по одному столбцу из пар с |r| > corr_limit.
    Порядок столбцов задаёт приоритет: при дублировании остаётся тот, что левее."""
    dropped: dict[str, str] = {}
    cols = [c for c in x.columns]
    for c in cols:
        share = float(x[c].value_counts(normalize=True, dropna=False).iloc[0])
        if share > const_share:
            dropped[c] = f"одно значение занимает {share * 100:.1f} % строк"
    left = [c for c in cols if c not in dropped]
    num = [c for c in left if not isinstance(x[c].dtype, pd.CategoricalDtype)]
    corr = x[num].astype("float64").corr().abs()
    for i, a in enumerate(num):
        if a in dropped:
            continue
        for b in num[i + 1:]:
            if b not in dropped and corr.loc[a, b] > corr_limit:
                dropped[b] = f"повторяет {a} (|r| = {corr.loc[a, b]:.2f})"
    return [c for c in cols if c not in dropped], dropped


def modeling_rows(feat: pd.DataFrame) -> pd.DataFrame:
    """Строки для кластеров и моделей: последняя версия товара, цель известна и правдоподобна (до 5000).
    Старые версии одного штрихкода убираются, чтобы почти одинаковые записи не попали и в обучение, и в тест.
    Файл features.parquet при этом не меняется."""
    ok = feat["is_latest_version"].astype(bool) & feat[TARGET].notna() & (feat[TARGET] <= cfg.SERVING_IMPLAUSIBLE)
    return feat.loc[ok].reset_index(drop=True)


def feature_columns(feat: pd.DataFrame) -> list[str]:
    """Колонки, которые подают в модель: всё, кроме ключа, цели и служебных."""
    return [c for c in feat.columns if c not in [KEY, TARGET] + SERVICE]


# ------------------------------------------------------------------ признаки для сервиса (работа 4)
# Признаки, которые можно построить из полей запроса /predict. Без brand_owner_freq и brand_name_freq:
# частоты брендов в витрине есть, а словаря «бренд -> частота» у сервиса нет.
SERVICE_FEATURES = [
    "category_freq", "group_med_text_len", "dev_text_len", "group_med_pkg_g", "dev_pkg_g",
    "text_len", "avg_word_len", "upper_share", "first_ingredient_len", "n_parens", "n_percent", "n_entities",
    *[f"has_{w}" for w in cfg.WORD_FLAGS],
    "package_weight_g", "has_package_weight", "year", "month", "weekday", "is_weekend", "avail_lag_days",
    "data_source",
]
GROUP_STAT_COLUMNS = ["category_freq", "group_med_text_len", "group_med_pkg_g"]


def group_stat_table(feat: pd.DataFrame) -> pd.DataFrame:
    """Агрегаты по группе из витрины: значения внутри группы одинаковы, берётся первое непустое."""
    g = feat["branded_food_category"].astype("object")
    return feat.groupby(g)[GROUP_STAT_COLUMNS].first()


def request_features(raw: pd.DataFrame, group_stats: pd.DataFrame) -> pd.DataFrame:
    """Признаки по исходным полям записи. Те же функции text_features и date_features собирают витрину.

    raw: group, ingredients, package_weight_g, package_volume_ml, modified_date, available_date, data_source.
    group_stats: таблица group_stat_table(витрина). Группа обязана в ней быть."""
    txt = text_features(raw["ingredients"])
    modified = pd.to_datetime(raw["modified_date"])
    available = pd.to_datetime(raw["available_date"])
    dates = date_features(modified, available, pd.Series(pd.NaT, index=raw.index, dtype=modified.dtype))
    g = group_stats.reindex(raw["group"].astype("object").to_numpy())
    pkg_g = pd.to_numeric(raw["package_weight_g"]).astype("float32")
    pkg_ml = pd.to_numeric(raw["package_volume_ml"]).astype("float32")
    out = pd.concat([txt, dates], axis=1)
    out["category_freq"] = g["category_freq"].to_numpy("float32")
    out["group_med_text_len"] = g["group_med_text_len"].to_numpy("float32")
    out["dev_text_len"] = (txt["text_len"].to_numpy("float32") - out["group_med_text_len"].to_numpy("float32"))
    out["group_med_pkg_g"] = g["group_med_pkg_g"].to_numpy("float32")
    out["dev_pkg_g"] = pkg_g.to_numpy("float32") - out["group_med_pkg_g"].to_numpy("float32")
    out["package_weight_g"] = pkg_g.to_numpy("float32")
    out["has_package_weight"] = (pkg_g.notna() | pkg_ml.notna()).to_numpy()
    out["data_source"] = raw["data_source"].astype("object").to_numpy()
    return out[SERVICE_FEATURES]


def describe_sources(kept: list[str], dropped: dict[str, str]) -> pd.DataFrame:
    """Таблица состава витрины по источникам (таблица 7 отчёта)."""
    rows = []
    for s in SOURCES:
        names = [c for c, (src, _) in CATALOG.items() if src == s]
        k = [c for c in names if c in kept]
        d = [c for c in names if c in dropped]
        rows.append({"Источник": s, "Колонок": len(k), "Примеры": ", ".join(k[:4]),
                     "Отброшено при отборе": ", ".join(d) if d else "-"})
    rows.append({"Источник": "Итого", "Колонок": len(kept), "Примеры": "",
                 "Отброшено при отборе": str(len(dropped))})
    return pd.DataFrame(rows)


def write_features_md(feat: pd.DataFrame, kept: list[str], dropped: dict[str, str],
                      path: Path = cfg.FEATURES_MD) -> Path:
    lines = ["# FEATURES: описание витрины признаков",
             "",
             "Файл создаёт `python -m src.features` вместе с `data/processed/features.parquet`.",
             "Ключ записи - `fdc_id`, цель - `serving_size_std` (размер порции, г или мл).",
             "Служебные колонки `is_latest_version` и `branded_food_category` в модель не подаются.",
             "",
             "| Колонка | Тип | Источник | Как получена | Модель |",
             "|---------|-----|----------|--------------|--------|"]
    for c in kept:
        src, how = CATALOG[c]
        lines.append(f"| {c} | {feat[c].dtype} | {src} | {how} | да |")
    lines += ["", f"Колонок в модель: {len(kept)} (без ключа, цели и служебных).", "",
              "## Отброшено при отборе", "",
              "| Колонка | Причина |", "|---------|---------|"]
    lines += [f"| {c} | {r} |" for c, r in dropped.items()] or ["| - | ничего не отброшено |"]
    lines += ["", "## Исключено из модели как источник утечки", "",
              "Этих колонок в витрине нет: они содержат цель или рассчитаны по ней.", "",
              "| Колонка clean.parquet | Причина |", "|-----------------------|---------|"]
    lines += [f"| {c} | {r} |" for c, r in cfg.LEAKAGE.items()]
    lines += ["", "Агрегатов цели по группе в витрине нет: медиана цели по категории, посчитанная на "
              "всём наборе, содержит ответ для каждой записи."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build(clean_path: Path = cfg.CLEAN_PARQUET, out_path: Path = cfg.FEATURES_PARQUET,
          df: pd.DataFrame | None = None) -> dict:
    """Полная сборка витрины. Возвращает сведения об отборе (они же пишутся в results/features)."""
    if df is None:
        from . import io_utils as io
        df = io.read_parquet(clean_path, columns=CLEAN_COLUMNS)
    cand = build_features(df)
    cols = [c for c in cand.columns if c in CATALOG]
    kept, dropped = select_features(cand[cols])
    feat = cand[[KEY, TARGET] + SERVICE + kept]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(out_path, index=False)
    write_features_md(feat, kept, dropped)
    if len(kept) < 20:
        print(f"ВНИМАНИЕ: в витрине {len(kept)} признаков, нужно не меньше 20")
    info = {"rows": int(len(feat)), "candidates": len(cols), "kept": kept, "dropped": dropped}
    cfg.FEATURES_RESULTS.mkdir(parents=True, exist_ok=True)
    (cfg.FEATURES_RESULTS / "selection.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def main() -> None:
    info = build()
    print(f"Витрина: {info['rows']} строк, признаков после отбора: {len(info['kept'])} "
          f"(кандидатов {info['candidates']}); записан {cfg.FEATURES_PARQUET}")
    for c, r in info["dropped"].items():
        print("  отброшен", c, "-", r)


if __name__ == "__main__":
    main()
