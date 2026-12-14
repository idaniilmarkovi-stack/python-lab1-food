"""Генерирует notebooks/03_eda.ipynb (работа 2). Блокноты 01 и 02 не трогает.

Тексты наблюдений лежат в словаре OBS; пока в нём заглушки, их заменяют после расчёта на полном наборе.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS_FILE = ROOT / "tools" / "eda_observations.json"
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
sys.path.insert(0, str(ROOT))"""

cells = [
    md("# 03. Разведочный анализ очищенного набора\n"
       "Исходник: `data/processed/clean.parquet` из работы 1 (репозиторий и окружение те же). Расчёт лежит в `src/eda.py`, "
       "блокнот вызывает его функции и хранит промежуточные результаты: таблицы, число строк, рисунки. "
       "Файл `clean.parquet` не изменяется, каталог `data/raw` не читается."),
    md("## Шаг 1. Окружение и чтение данных\n"
       "Читаются только нужные столбцы: цель, дата, группа и два флага выбросов из работы 1 (для сверки)."),
    code(SETUP + """
import pandas as pd
from IPython.display import display
from src import config as cfg, eda
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
print(eda.versions())
df = eda.load()
print(df.shape, round(df.memory_usage(deep=True).sum() / 1e6, 1), 'МБ')
display(df.dtypes.astype(str).to_frame('dtype'))"""),
    md("## Шаг 2. Цель, дата и группа\n"
       "**Целевая переменная — `serving_size_std`.** Это размер порции в граммах или миллилитрах: число с порядком и осмысленной единицей. "
       "Идентификатор, свободный текст и служебные флаги целью не подходят. Единая шкала получена в работе 1 из `serving_size` и его единицы "
       "(мг и мкг пересчитаны в граммы; граммы и миллилитры считаются одной шкалой, потому что для большинства пищевых продуктов "
       "плотность близка к 1 г/мл).\n\n"
       "**Дата — `modified_date`** (дата последнего изменения записи). Период — месяц: ряд охватывает несколько лет, на уровне дня он превращается в шум.\n\n"
       "**Группа — `branded_food_category`** (категория продукта, 447 значений). Значения повторяются: на одну категорию в среднем приходятся тысячи записей, "
       "поэтому по ней можно считать агрегаты."),
    code("""s = df[cfg.EDA_TARGET]
print('цель:', cfg.EDA_TARGET, '| дата:', cfg.EDA_DATE, '| группа:', cfg.EDA_GROUP, '| период:', cfg.EDA_PERIOD)
print('строк:', len(df), '| значений цели:', int(s.notna().sum()), '| без категории:', int(df[cfg.EDA_GROUP].isna().sum()))
print('даты:', df[cfg.EDA_DATE].min(), '...', df[cfg.EDA_DATE].max())
print('категорий:', df[cfg.EDA_GROUP].nunique(), '| записей на категорию (в среднем):', round(len(df) / df[cfg.EDA_GROUP].nunique()))"""),
    md("## Шаг 3. Распределение целевой переменной (таблица 1)\n"
       "Рядом со средним стоит медиана; скошенность называют: вправо или влево. Логарифмический масштаб и бутстрап-интервал медианы относятся к работе 3."),
    code("""t1 = eda.summarize_target(s)
display(t1)
print('скошенность направлена', t1.attrs['direction'])
eda.save_table(t1, 'table1_target')"""),
    obs("table1", "Вывод по таблице 1"),
    md("## Шаг 4. Динамика по датам (таблица 2)\n"
       "Ряд собирается по месяцу. Календарь строится от минимальной до максимальной даты, пустые периоды остаются с нулём записей."),
    code("""ts = eda.period_series(df)
empty = ts[ts['n'] == 0]
print('периодов в календаре:', len(ts), '| пустых:', len(empty))
display(ts.head(3)); display(ts.tail(3))
display(empty.head(10))
t2 = eda.pick_periods(ts)
display(t2)
eda.save_table(ts, 'series_full'); eda.save_table(t2, 'table2_periods')"""),
    md("## Шаг 5. Агрегаты по группам и сводная таблица (таблица 3)\n"
       "По каждой категории: число записей, медиана, среднее цели, доля пропусков цели. Редкие категории (доля меньше 1 % записей) "
       "на диаграмме сливаются в «Прочие»; в таблице 3 остаются отдельными строками."),
    code("""agg = eda.group_aggregates(df)
display(agg.head(12))
print('категорий в таблице:', len(agg))
eda.save_table(agg, 'table3_groups')
agg_plot, n_merged, threshold = eda.aggregate_for_plot(df)
print(f'порог: {cfg.RARE_SHARE:.0%} записей = {threshold:.0f} строк; слито категорий: {n_merged}; на диаграмме строк: {len(agg_plot)}')
display(agg_plot)
pv = eda.pivot_median(df)
display(pv.round(1))
eda.save_table(agg_plot, 'groups_for_plot'); eda.save_table(pv, 'pivot_median')"""),
    md("**Порог слияния редких категорий и число слитых категорий.** " + OBS.get("merge", PLACEHOLDER)),
    md("## Шаг 6. Аномалии (таблица 4)\n"
       "**Правила названы до построения рисунка и не менялись после него.**\n\n"
       "1. Межквартильный размах: значение вне границ `Q1 − 1,5·IQR … Q3 + 1,5·IQR`, где IQR — разность третьего и первого квартилей.\n"
       "2. Z-оценка: `|z| > 3`, где z показывает, на сколько стандартных отклонений значение отстоит от среднего.\n\n"
       "Функции возвращают маску (истина у отмеченной строки) и число отмеченных; строки из `clean.parquet` не удаляются."),
    code("""m1, n1 = eda.anomaly_iqr(s)
m2, n2 = eda.anomaly_z(s)
lo, hi = eda.iqr_fences(s)
print(f'правило 1: границы {lo:.1f} ... {hi:.1f}, отмечено {n1}')
print(f'правило 2: отмечено {n2}')
t4 = eda.compare_rules(m1, m2, len(df))
display(t4)
eda.save_table(t4, 'table4_anomalies')
lab1 = eda.compare_with_lab1(df, m1)
print('сверка с решением работы 1 (IQR и MAD по отдельным единицам):', lab1)
eda.save_json({'iqr_fences': [lo, hi], 'n_iqr': n1, 'n_z': n2, 'lab1': lab1, 'rows': len(df)}, 'anomalies')"""),
    obs("anomalies", "Вывод по таблице 4"),
    md("## Шаг 7. Цикл Python и numpy (таблица 5)\n"
       "Метрика — среднее цели. Значения одни и те же; сначала результаты сверяются, потом замеряется время "
       "(один прогон на разогрев не учитывается, затем три повтора, в таблицу идёт медиана)."),
    code("""bench = eda.bench_mean(s)
t5 = pd.DataFrame({
    'Способ': ['Цикл Python', 'numpy', 'Отношение цикл / numpy', 'Число значений'],
    'Медиана времени, с': [bench['t_loop_s'], bench['t_numpy_s'], bench['ratio'], None],
    'Значение метрики': [bench['mean_loop'], bench['mean_numpy'], None, bench['n_values']]}).set_index('Способ')
display(t5)
print(eda.versions())
eda.save_table(t5, 'table5_bench'); eda.save_json({**bench, **eda.versions()}, 'bench')"""),
    obs("bench", "Вывод по таблице 5"),
    md("## Шаг 8. Шесть рисунков\n"
       "Файлы рисунков сохраняются в каталог `plots/` (он добавлен в `.gitignore`). Под каждым рисунком стоит одно наблюдение по своим числам."),
    md("### Рисунок 1. Гистограмма целевой переменной"),
    code("fig = eda.plot_hist(s)"),
    obs("fig1"),
    md("### Рисунок 2. Цель в разрезе групп"),
    code("fig = eda.plot_groups(df)"),
    obs("fig2"),
    md("### Рисунок 3. Ряд по датам"),
    code("fig = eda.plot_series(ts)"),
    obs("fig3"),
    md("### Рисунок 4. Столбчатая диаграмма агрегата по группам"),
    code("fig = eda.plot_group_bar(agg_plot)"),
    obs("fig4"),
    md("### Рисунок 5. Тепловая карта сводной таблицы"),
    code("fig = eda.plot_heatmap(pv)"),
    obs("fig5"),
    md("### Рисунок 6. Отметка аномалий на распределении"),
    code("fig = eda.plot_anomalies(s, m1, m2)"),
    obs("fig6"),
    md("## Шаг 9. Проверка\n"
       "Блокнот выполняется сверху вниз после перезапуска ядра. Расчёт агрегата, маски аномалий и метрика для замера вызываются из `src/eda.py`. "
       "Каталоги `data/` и `plots/` в репозиторий не попадают."),
    code("""import os
print(sorted(os.listdir(cfg.PLOTS)))
print(sorted(os.listdir(cfg.EDA_RESULTS)))"""),
    md("## Что переходит в лабораторную работу 3\n" + OBS.get("next", PLACEHOLDER)),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebooks" / "03_eda.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("notebooks/03_eda.ipynb:", len(cells), "ячеек")
