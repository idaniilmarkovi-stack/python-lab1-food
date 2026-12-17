"""Генерирует блокноты работы 3: notebooks/04_stats ... 08_models.ipynb.

Тексты наблюдений лежат в tools/lab3_observations.json; пока файла нет, в ячейках стоят заглушки.
Блокноты 01-03 не трогаются.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_FILE = ROOT / "tools" / "lab3_observations.json"
PLACEHOLDER = "(текст вписывается после расчёта на полном наборе)"
OBS = json.loads(OBS_FILE.read_text(encoding="utf-8")) if OBS_FILE.exists() else {}


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": t.strip("\n").splitlines(True)}


def obs(key, title="Наблюдение"):
    return md(f"**{title}.** {OBS.get(key, PLACEHOLDER)}")


SETUP = """import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
from IPython.display import display
from src import config as cfg
from src.reporting import save_table, save_json, versions
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 120)
print(versions())"""


def write(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks" / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(name, len(cells), "ячеек")


# ======================================================================= 04 статистика
H = """## Три гипотезы (записаны до расчёта)
Гипотезы, тесты, уровень значимости и важная для предметной области величина различия фиксируются здесь, до любого расчёта. Блокнот коммитится в таком виде, и история git показывает, что формулировки появились раньше результата. Уровень значимости для всех тестов 0,05.

**Гипотеза 1 (Манна-Уитни): шоколад и конфеты.**
- H0: распределение размера порции в категориях «Chocolate» и «Candy» одно и то же.
- H1: распределения различаются (двусторонняя альтернатива).
- Тест: Манна-Уитни, нормальность не нужна, цель скошена. Важное различие: медианы отличаются не меньше чем на **3 г или мл** (около 10 % типичной порции в этих категориях). Эффект - разность медиан с бутстрап-интервалом.
- Основание: в работе 2 медианы этих категорий оказались рядом (около 30-35), и вопрос в том, различаются ли они практически.

**Гипотеза 2 (Краскела-Уоллиса): закусочные категории.**
- H0: в шести категориях («Popcorn, Peanuts, Seeds & Related Snacks», «Candy», «Cheese», «Cookies & Biscuits», «Chips, Pretzels & Snacks», «Chocolate») распределения размера порции совпадают.
- H1: хотя бы одна категория отличается.
- Тест: Краскела-Уоллиса; при значимом результате - попарные тесты Манна-Уитни (15 пар) с поправкой Холма. Важное различие: **3 г или мл** между медианами пары. Эффект - размах медиан по шести категориям.
- Основание: в работе 2 у закусочных категорий медианы лежали в узком диапазоне 28-35.

**Гипотеза 3 (z-тест двух долей): новая этикетка и мороженое.**
- H0: доля записей категории «Ice Cream & Frozen Yogurt» с порцией не меньше 80 г или мл одинакова до и после 2020-01-01.
- H1: доли различаются (двусторонняя альтернатива).
- Тест: z-тест двух долей, proportions_ztest. Важное различие: **5 процентных пунктов**. Эффект - разность долей в процентных пунктах с 95-процентным интервалом.
- Основание: дата выбрана по событию, а не по графику: 1 января 2020 года - срок перехода крупных производителей на обновлённую этикетку FDA, по которой порция мороженого пересчитана с 1/2 до 2/3 стакана. Наблюдение работы 2: медиана порции этой категории выросла с 72 (2018) до 89 (2022). Порог 80 г или мл лежит между этими значениями."""

nb04 = [
    md("# 04. Статистика: распределение, бутстрап, гипотезы, корреляции\n"
       "Исходник: `data/processed/clean.parquet` из работы 1. Расчёт лежит в `src/stats.py`, блокнот вызывает его функции. "
       "Цель - `serving_size_std` (размер порции, г или мл), группа - `branded_food_category`, дата - `modified_date` (как в работе 2)."),
    md("## Шаг 1. Окружение и чтение данных"),
    code(SETUP + """
from src import stats
N_BOOT = cfg.N_BOOT          # итоговый расчёт: 2000 повторов; для отладки можно поставить cfg.N_BOOT_DEBUG (200)
df = stats.load()
print(df.shape, round(df.memory_usage(deep=True).sum() / 1e6, 1), 'МБ')"""),
    md(H),
    md("## Шаг 2. Распределение и бутстрап (таблица 2)\n"
       "Среднее, медиана и асимметрия в исходной шкале и после `log1p`; бутстрап-интервал медианы на всех значениях цели."),
    code("""y = df[cfg.EDA_TARGET]
summ = stats.target_summary(y, n_boot=N_BOOT)
t2 = pd.DataFrame({'Показатель': ['Среднее', 'Медиана', 'Асимметрия в исходной шкале', 'Асимметрия после log1p',
                                  '95-процентный бутстрап-интервал медианы', 'Число повторов бутстрапа'],
                   'Значение': [round(summ['mean'], 2), summ['median'], round(summ['skew'], 2), round(summ['skew_log1p'], 2),
                                f"{summ['ci_low']:.4g} - {summ['ci_high']:.4g}", summ['n_boot']]})
display(t2)
print('наблюдений:', summ['n'])
save_table(t2, cfg.STATS_RESULTS, 'table2_target'); save_json(summ, cfg.STATS_RESULTS, 'summary')"""),
    md("### Рисунок 1. Гистограмма в обычном и логарифмическом масштабе"),
    code("path, fig = stats.plot_hist_two(y, summ)"),
    obs("fig1"),
    md("## Шаг 3. Проверка трёх гипотез (таблица 3)\n"
       "Расчёт выполняется после коммита блокнота с формулировками гипотез."),
    md("### Гипотеза 1. Манна-Уитни"),
    code("""h1 = stats.hypothesis_1(df, n_boot=N_BOOT)
display(pd.Series(h1).to_frame('значение'))
save_json(h1, cfg.STATS_RESULTS, 'h1')"""),
    md("### Гипотеза 2. Краскела-Уоллиса и попарные тесты с поправкой Холма"),
    code("""h2, pairs = stats.hypothesis_2(df)
display(pd.Series({k: v for k, v in h2.items() if k != 'medians'}).to_frame('значение'))
display(pd.Series(h2['medians']).to_frame('медиана'))
display(pairs.round(4))
save_json(h2, cfg.STATS_RESULTS, 'h2'); save_table(pairs, cfg.STATS_RESULTS, 'h2_pairs')"""),
    md("### Гипотеза 3. z-тест двух долей"),
    code("""h3 = stats.hypothesis_3(df)
display(pd.Series(h3).to_frame('значение'))
save_json(h3, cfg.STATS_RESULTS, 'h3')"""),
    md("### Таблица 3. Сводка по гипотезам"),
    code("""t3 = pd.DataFrame([
    {'№': 1, 'Гипотеза': 'Порции в «Chocolate» и «Candy» различаются', 'Тест': 'Манна-Уитни',
     'p-значение': f"{h1['p']:.3g}", 'Размер эффекта': f"разность медиан {h1['diff']:+.1f}, интервал [{h1['ci_low']:.1f}; {h1['ci_high']:.1f}]",
     'Вывод': h1['verdict']},
    {'№': 2, 'Гипотеза': 'Порции в шести закусочных категориях различаются', 'Тест': 'Краскела-Уоллиса',
     'p-значение': f"{h2['p']:.3g}", 'Размер эффекта': f"размах медиан {h2['spread']:.1f}; значимых пар после Холма: {h2['n_significant']} из {h2['n_pairs']}",
     'Вывод': h2['verdict']},
    {'№': 3, 'Гипотеза': 'Доля порций ≥ 80 г/мл в «Ice Cream & Frozen Yogurt» изменилась после 2020-01-01', 'Тест': 'z-тест долей',
     'p-значение': f"{h3['p']:.3g}", 'Размер эффекта': f"{h3['diff_pp']:+.1f} п.п., интервал [{h3['ci_low_pp']:.1f}; {h3['ci_high_pp']:.1f}]",
     'Вывод': h3['verdict']}])
display(t3)
save_table(t3, cfg.STATS_RESULTS, 'table3_hypotheses')"""),
    obs("hypotheses", "Вывод по гипотезам"),
    md("## Шаг 4. Корреляции и парадокс Симпсона\n"
       "Числовые столбцы: цель, масса и объём упаковки, длина состава, число запятых в составе, число дней от начала наблюдений и доля категории. "
       "Матрицы считаются на случайной выборке `cfg.CORR_SAMPLE` строк."),
    code("""num = stats.numeric_frame(df)
pear, spear, gap, best = stats.correlation_gap(num)
display(pear.round(2)); display(spear.round(2))
print('наибольшее расхождение:', best)
save_table(gap.round(3), cfg.STATS_RESULTS, 'corr_gap', index=True); save_json(best, cfg.STATS_RESULTS, 'corr_best')"""),
    md("### Рисунок 2. Разность матриц корреляции"),
    code("path, fig = stats.plot_corr_gap(gap)"),
    obs("fig2"),
    md("### Рисунок 3. Парадокс Симпсона\n"
       "Связь: наличие слова «sugar» в составе и размер порции; группы - 12 крупнейших категорий. "
       "Пара выбрана заранее по смыслу (сладкие и несладкие продукты входят в категории в разных долях), а не перебором."),
    code("""tab, simp = stats.simpson_table(df)
display(tab.round(2)); print(simp)
save_table(tab.round(3), cfg.STATS_RESULTS, 'simpson', index=True); save_json(simp, cfg.STATS_RESULTS, 'simpson')
path, fig = stats.plot_simpson(tab, simp)"""),
    obs("fig3"),
    md("## Проверка\nБлокнот выполняется сверху вниз после перезапуска ядра."),
    code("""import os
print(sorted(os.listdir(cfg.STATS_RESULTS)))"""),
]
write("04_stats.ipynb", nb04)

# ======================================================================= 05 ряд
nb05 = [
    md("# 05. Временной ряд, декомпозиция и наивный прогноз\n"
       "Ряд - число записей по месяцам `modified_date` (как в работе 2). Расчёт лежит в `src/series.py`."),
    md("## Шаг 1. Ряд и окно расчёта"),
    code(SETUP + """
from src import series as T
df = T.load()
s = T.build_series(df)
window, info = T.analysis_window(s)
print(info)
display(s.head(3)); display(s.tail(3))
save_table(s.rename('records').reset_index(), cfg.SERIES_RESULTS, 'series_full'); save_json(info, cfg.SERIES_RESULTS, 'window')"""),
    md("Пустые месяцы остаются в ряду с нулём записей. Для декомпозиции и прогноза берётся окно: начало - сразу после последнего пустого "
       "месяца, неполный последний месяц отбрасывается (правило описано в `analysis_window`)."),
    md("## Шаг 2. Сглаживание"),
    code("""sm = T.smooth(s)
display(sm.tail(5))
path, fig = T.plot_smooth(sm)"""),
    obs("fig4", "Рисунок 4. Ряд и сглаживание: наблюдение"),
    md("## Шаг 3. Декомпозиция, выбросы по остатку и переломы"),
    code("""parts = T.decompose(window, cfg.SERIES_SEASON)
print('декомпозиция выполнена:', parts is not None, '| периодов в окне:', len(window), '| сезон:', cfg.SERIES_SEASON)
out, spread = T.residual_outliers(parts.resid)
print('робастное отклонение остатка:', round(spread, 2), '| выбросов:', len(out))
display(out.round(1).to_frame('остаток'))
breaks = T.break_candidates(window, cfg.BREAK_WINDOW)
display(breaks.round(1))
path, fig = T.plot_decomposition(window, parts)"""),
    obs("fig5", "Рисунок 5. Декомпозиция: наблюдение"),
    md("## Шаг 4. Автокорреляция ряда без тренда (по разностям соседних периодов)"),
    code("""acf = T.acf_table(window, 2 * cfg.SERIES_SEASON)
top = acf.loc[acf['acf'].abs().idxmax()]
print('наибольшая по модулю автокорреляция: лаг', int(top['lag']), 'значение', round(top['acf'], 3), '| граница 95 %:', round(top['band'], 3))
display(acf.round(3).T)
path, fig = T.plot_acf(acf, cfg.SERIES_SEASON)"""),
    obs("fig6", "Рисунок 6. Автокорреляция: наблюдение"),
    md("### Таблица 4. Параметры ряда"),
    code("""t4 = pd.DataFrame({'Показатель': ['Величина ряда и период агрегации', 'Число периодов, из них пустых', 'Окно скользящего среднего',
                                      'Период сезонности', 'Лаг с наибольшей автокорреляцией и её значение',
                                      'Выбросы по остатку: число и периоды', 'Точки перелома и их объяснение'],
                   'Значение': ['число записей, месяц', f"{info['periods_total']}, из них пустых {info['periods_empty']}",
                                f'{cfg.SERIES_WINDOW} периода (центрированное)', f'{cfg.SERIES_SEASON} (годовой цикл)',
                                f"лаг {int(top['lag'])}: {top['acf']:.2f}",
                                f"{len(out)}: " + ', '.join(str(p)[:7] for p in out.index),
                                ', '.join(str(p)[:7] for p in breaks.index) + ' (объяснение вписывается в выводе)']})
display(t4)
save_table(t4, cfg.SERIES_RESULTS, 'table4_series'); save_table(acf, cfg.SERIES_RESULTS, 'acf')
save_table(out.rename('resid').reset_index(), cfg.SERIES_RESULTS, 'outliers'); save_table(breaks.reset_index(), cfg.SERIES_RESULTS, 'breaks')"""),
    obs("series_summary", "Вывод по таблице 4"),
    md("## Шаг 5. Группы: ряды, приведённые к индексу"),
    code("""gs = T.group_series(df, cfg.INDEX_GROUPS, window.index)
idx = gs.apply(T.to_index)
display(gs.sum().to_frame('записей в окне')); display(idx.describe().round(1))
save_table(idx.round(2).reset_index(), cfg.SERIES_RESULTS, 'group_index')
path, fig = T.plot_indices(idx)"""),
    obs("fig7", "Рисунок 7. Индексы групп: наблюдение"),
    md("## Шаг 6. Наивный прогноз на отложенном хвосте\n"
       "Последние `cfg.SERIES_TAIL` месяцев отрезаются до расчёта. Окно среднего k и период сезонности заданы заранее в `config.py` и по хвосту не подбирались."),
    code("""ft, tail, preds = T.forecast_table(window)
ft['Комментарий'] = ''
display(ft.round(2)); display(tail.to_frame('факт'))
t5 = pd.concat([ft, pd.DataFrame([{'Правило': 'Длина хвоста h, периодов', 'MAE': cfg.SERIES_TAIL}])], ignore_index=True)
save_table(t5.round(2), cfg.SERIES_RESULTS, 'table5_forecast')
path, fig = T.plot_forecast(window, tail, preds)"""),
    obs("fig8", "Рисунок 8. Прогноз на хвосте: наблюдение"),
    md("## Проверка\nБлокнот выполняется сверху вниз после перезапуска ядра."),
    code("""import os
print(sorted(os.listdir(cfg.SERIES_RESULTS)))"""),
]
write("05_series.ipynb", nb05)

# ======================================================================= 06 признаки
nb06 = [
    md("# 06. Признаки: текст, таблица, отбор и витрина\n"
       "Текстовый столбец - `ingredients` (состав продукта, очищен в работе 1). Расчёт лежит в `src/features.py`; "
       "та же сборка запускается командой `python -m src.features`."),
    md("## Шаг 1. Чтение данных"),
    code(SETUP + """
from src import features as F, io_utils as io
df = io.read_parquet(cfg.CLEAN_PARQUET, columns=F.CLEAN_COLUMNS)
print(df.shape, round(df.memory_usage(deep=True).sum() / 1e6, 1), 'МБ')"""),
    md("## Шаг 2. Текст: словарь, биграммы, регулярные выражения\n"
       "Очистка: нижний регистр, `ё` заменяется на `е`. Токены - латинские слова длиннее двух букв без стоп-слов. "
       "Частотный анализ считается на случайной выборке `cfg.TEXT_SAMPLE` строк с `random_state`."),
    code("""print('регулярные выражения сущностей:'); print(' доля  :', F.PERCENT.pattern); print(' E-код :', F.ECODE.pattern); print(' витамин:', F.VITAMIN.pattern)
sample = df.sample(n=min(cfg.TEXT_SAMPLE, len(df)), random_state=cfg.RANDOM_STATE)
sample = sample.assign(text=F.normalize_text(sample[cfg.TEXT_COL]))
freq, pairs = F.word_counts(sample['text'])
top30 = F.top_table(freq, pairs, 30)
display(top30.head(10))
save_table(top30, cfg.FEATURES_RESULTS, 'top30_words_bigrams')
save_table(top30.head(5), cfg.FEATURES_RESULTS, 'table6_words')
print('записей в выборке:', len(sample), '| разных слов:', len(freq))"""),
    obs("table6", "Вывод по таблице 6"),
    md("### Рисунок 9. Лексика во времени\nДоля записей года, в составе которых встречается слово; выбраны пять слов из частотного словаря."),
    code("""words = [w for w, _ in freq.most_common(40) if w in ('sugar', 'salt', 'water', 'flour', 'oil', 'milk', 'natural', 'citric')][:5]
if len(words) < 5:
    words = [w for w, _ in freq.most_common(5)]
years = sample['modified_date'].dt.year
share = F.lexicon_share(sample['text'], years, words)
share = share[share.index >= share.index.max() - 7]
display((share * 100).round(1))
save_table((share * 100).round(2), cfg.FEATURES_RESULTS, 'lexicon_share', index=True)
path, fig = F.plot_lexicon(share)"""),
    obs("fig9", "Рисунок 9. Лексика во времени: наблюдение"),
    md("### TF-IDF: характерные слова категорий"),
    code("""sub = sample[sample['branded_food_category'].astype(object).isin(cfg.TFIDF_GROUPS)]
tf = F.tfidf_by_group(sub['text'], sub['branded_food_category'].astype(object), cfg.TFIDF_GROUPS)
display(tf)
save_table(tf, cfg.FEATURES_RESULTS, 'tfidf_by_group')"""),
    md("## Шаг 3. Витрина признаков и отбор\n"
       "Источники: категории (частотное кодирование), дата, агрегаты по группе, текст и исходные числовые. Агрегатов цели нет. "
       "Отбор убирает столбцы, у которых одно значение занимает больше 95 % строк, и один столбец из каждой пары с |r| > 0,9."),
    code("""info = F.build(df=df)
print('строк:', info['rows'], '| кандидатов:', info['candidates'], '| после отбора:', len(info['kept']))
display(pd.Series(info['dropped'], name='причина').to_frame())"""),
    md("### Таблица 7. Состав витрины по источникам"),
    code("""t7 = F.describe_sources(info['kept'], info['dropped'])
display(t7)
save_table(t7, cfg.FEATURES_RESULTS, 'table7_sources')
feat = pd.read_parquet(cfg.FEATURES_PARQUET)
display(feat.dtypes.astype(str).to_frame('тип')); display(feat.head(3).T)
print('FEATURES.md:', cfg.FEATURES_MD.exists(), '| features.parquet:', cfg.FEATURES_PARQUET.exists())"""),
    obs("features", "Вывод по таблице 7"),
    md("## Проверка\nФайл `FEATURES.md` создаётся вместе с витриной и коммитится."),
]
write("06_features.ipynb", nb06)

# ======================================================================= 07 кластеры
nb07 = [
    md("# 07. Сегменты: KMeans, DBSCAN, PCA\n"
       "Кластеры считаются на случайной выборке `cfg.CLUSTER_SAMPLE` строк витрины (последние версии товаров, цель известна и не больше 5000) "
       "с `random_state`. Цель в кластеризацию не входит, по ней сегменты только описываются."),
    md("## Шаг 1. Выборка и стандартизация"),
    code(SETUP + """
from src import clusters as C
sample = C.load_sample()
cols = C.numeric_columns(sample)
x = C.standardize(sample, cols)
print('записей в выборке:', len(sample), '| признаков в кластеризации:', len(cols))
print(cols)"""),
    md("## Шаг 2. Подбор числа кластеров: локоть и силуэт (таблица 8)"),
    code("""scan = C.scan_k(x)
display(scan.round(3))
path, fig = C.plot_elbow(scan)"""),
    obs("fig10", "Рисунок 10. Локоть и силуэт: наблюдение"),
    md("### DBSCAN\nСетка `eps` берётся из квантилей расстояния до десятого соседа; выбирается наименьший `eps`, при котором доля шума не больше 20 %."),
    code("""db, eps = C.dbscan_search(x)
display(db.round(3)); print('выбранный eps:', round(eps, 3))
t8 = scan.rename(columns={'k': 'Кластеров', 'inertia': 'Инерция', 'silhouette': 'Силуэт'}).copy()
t8.insert(0, 'Метод', ['KMeans, k = %d' % k for k in t8['Кластеров']]); t8['Доля шума'] = '-'
row = db[db['eps'] == eps].iloc[0]
t8 = pd.concat([t8[t8['Кластеров'] <= 8], pd.DataFrame([{'Метод': f'DBSCAN, eps = {eps:.2f}', 'Кластеров': int(row['clusters']), 'Инерция': '-',
                                                          'Силуэт': round(row['silhouette'], 3), 'Доля шума': round(row['noise_share'], 3)}])], ignore_index=True)
display(t8.round(3))
save_table(scan, cfg.CLUSTER_RESULTS, 'scan_k'); save_table(db, cfg.CLUSTER_RESULTS, 'dbscan'); save_table(t8.round(3), cfg.CLUSTER_RESULTS, 'table8_clusters')"""),
    md("## Шаг 3. Выбранное k, PCA и паспорт кластеров (таблица 9)\n"
       "Число кластеров выбирается по силуэту рядом с локтем и по тому, можно ли описать разбиение словами."),
    code("""import json
obs_file = ROOT / 'tools' / 'lab3_observations.json'
OBS = json.loads(obs_file.read_text(encoding='utf-8')) if obs_file.exists() else {}
K = int(OBS.get('k', 4))
print('выбрано k =', K)
labels, model = C.fit_kmeans(x, K)
path, fig, share = C.plot_pca(x, labels)
print('доля объяснённой дисперсии двух компонент:', round(share, 3))"""),
    obs("fig11", "Рисунок 11. PCA: наблюдение"),
    code("""names = OBS.get('cluster_names', {})
pas, near = C.passport(sample, x, labels, model.cluster_centers_, names)
display(pas); display(near)
save_table(pas, cfg.CLUSTER_RESULTS, 'table9_passport'); save_table(near, cfg.CLUSTER_RESULTS, 'near_center')"""),
    md("### Сопоставление кластеров с категориями продукта"),
    code("""ct, v = C.crosstab_group(sample, labels)
display(ct); print('V Крамера:', round(v, 3))
save_table(ct, cfg.CLUSTER_RESULTS, 'crosstab_group', index=True); save_json({'cramers_v': v, 'k': K, 'pca_share': share, 'sample': len(sample)}, cfg.CLUSTER_RESULTS, 'summary')"""),
    obs("clusters", "Вывод по кластерам"),
]
write("07_clusters.ipynb", nb07)

# ======================================================================= 08 модели
nb08 = [
    md("# 08. Модели: регрессия и классификация\n"
       "Модели считаются на случайной выборке `cfg.MODEL_SAMPLE` строк витрины (последние версии товаров, цель известна и не больше 5000). "
       "Разбиение 80 на 20 - случайное: запись описывает товар, а не момент времени, и модель не предсказывает будущее. "
       "Расчёт лежит в `src/models.py`; те же файлы создаёт `python -m src.models`."),
    md("## Шаг 1. Выборка, цели и разбиение\n"
       "Числовая цель: `serving_size_std` (внутри модели логарифмируется, ошибка считается в исходных единицах). "
       "Категориальная цель: порция выше медианы обучающей части (порог считается только по обучающей части)."),
    code(SETUP + """
from src import models as M, features as F
rows = M.load_rows()
d = M.split(rows)
print('в выборке:', len(rows), '| обучение:', len(d['X_train']), '| тест:', len(d['X_test']), '| признаков:', len(d['cols']))
print('порог классов, г или мл:', d['threshold'], '| доля класса 1 в обучении:', round(float(d['c_train'].mean()), 3))
print(d['cols'])"""),
    md("## Шаг 2. Утечка: какие колонки исключены из модели"),
    code("""display(pd.Series(cfg.LEAKAGE, name='причина').to_frame())
print('пересечение признаков с колонками утечки:', sorted(set(d['cols']) & set(cfg.LEAKAGE)))"""),
    obs("leakage", "Вывод об утечке"),
    md("## Шаг 3. Baseline, линейная модель и деревья (таблица 10)\n"
       "Параметры подбираются кросс-валидацией на обучающей части (5 блоков), тест считается один раз."),
    code("""t_reg, m_reg, e_reg = M.evaluate(M.regression_models(d['X_train']), d['X_train'], d['y_train'], d['X_test'], d['y_test'], 'regression')
display(t_reg.drop(columns=['cv_mean', 'cv_std'])); display(pd.DataFrame(e_reg).T)"""),
    code("""t_clf, m_clf, e_clf = M.evaluate(M.classification_models(d['X_train']), d['X_train'], d['c_train'], d['X_test'], d['c_test'], 'classification')
display(t_clf.drop(columns=['cv_mean', 'cv_std'])); display(pd.DataFrame(e_clf).T)
print('матрица ошибок лучшей модели [[TN, FP], [FN, TP]]:', e_clf[M.best_model(t_clf, 'classification')]['confusion'])
print('предупреждения об утечке:', M.leakage_warning(t_reg, e_reg, 'regression'), '|', M.leakage_warning(t_clf, e_clf, 'classification'))"""),
    code("""t10 = pd.concat([t_reg, t_clf])[['Задача', 'Модель', 'Кросс-валидация, среднее ± разброс', 'Тест']]
t10['Тест'] = t10['Тест'].round(3)
display(t10)
save_table(t10, cfg.MODEL_RESULTS, 'table10_models')
save_json({'regression': e_reg, 'classification': e_clf, 'threshold': d['threshold'], 'sample': len(rows), 'train': len(d['X_train']), 'test': len(d['X_test'])}, cfg.MODEL_RESULTS, 'extra_metrics')"""),
    obs("models", "Вывод по таблице 10"),
    md("## Шаг 4. Переобучение дерева решений (таблица 11)"),
    code("""curve = M.depth_curve(d['X_train'], d['y_train'], d['X_test'], d['y_test'])
display(curve.round(2)); save_table(curve.round(3), cfg.MODEL_RESULTS, 'table11_overfit')
path, fig = M.plot_depth(curve)"""),
    obs("fig12", "Рисунок 12. Переобучение: наблюдение"),
    md("## Шаг 5. Важность признаков и сохранение моделей (таблица 12)\n"
       "Перестановочная важность считается на тестовой части для лучшей по кросс-валидации модели каждой задачи."),
    code("""b_reg, b_clf = M.best_model(t_reg, 'regression'), M.best_model(t_clf, 'classification')
print('лучшие модели:', b_reg, '|', b_clf)
imp_reg = M.importance(m_reg[b_reg], d['X_test'], d['y_test'], 'regression')
imp_clf = M.importance(m_clf[b_clf], d['X_test'], d['c_test'], 'classification')
display(imp_reg.round(3)); display(imp_clf.round(4))
path, fig = M.plot_importance(imp_reg, f'Важность признаков, регрессия ({b_reg})', 'l3_13_importance_reg.png')
path, fig = M.plot_importance(imp_clf, f'Важность признаков, классификация ({b_clf})', 'l3_14_importance_clf.png')
save_table(imp_reg.round(4), cfg.MODEL_RESULTS, 'table12_importance_reg'); save_table(imp_clf.round(4), cfg.MODEL_RESULTS, 'importance_clf')"""),
    obs("fig13", "Рисунок 13. Важность признаков: наблюдение"),
    code("""meta = {'sample': len(rows), 'train': len(d['X_train']), 'test': len(d['X_test']), 'features': d['cols'], 'threshold_g_ml': d['threshold'],
        'best_regression': b_reg, 'best_classification': b_clf}
files = M.save_models(m_reg[b_reg], m_clf[b_clf], imp_reg, imp_clf, meta)
print([p.name for p in files])"""),
    md("## Проверка\nФайлы в `models/` создаёт и команда `python -m src.models` (тот же расчёт с теми же `random_state`)."),
]
write("08_models.ipynb", nb08)
