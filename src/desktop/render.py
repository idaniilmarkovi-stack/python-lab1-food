"""Раскладка ответов сервиса по строкам текста. Окно ничего не округляет и не пересчитывает:
значения берутся из ответа как есть, меняются только подписи."""


def _yes_no(value) -> str:
    return "да" if value else "нет"


def _or_dash(value) -> str:
    return "нет данных" if value is None else str(value)


def format_health(data: dict) -> str:
    return "\n".join([
        f"Статус: {data['status']}",
        f"Модель загружена: {_yes_no(data['model_loaded'])}",
        f"Строк в витрине: {data['features_rows']}",
        f"Версия модели: {_or_dash(data['model_version'])}",
    ])


def format_stats(data: dict) -> str:
    return "\n".join([
        f"Группа: {data['group']}",
        f"Число записей: {data['records']}",
        f"Медиана цели: {_or_dash(data['median'])}",
        f"Среднее цели: {_or_dash(data['mean'])}",
        f"Доля пропусков цели, %: {data['missing_pct']}",
    ])


def format_top(rows: list) -> str:
    if not rows:
        return "Список признаков пуст"
    return "\n".join(f"{i}. {r['feature']}: {r['importance']}" for i, r in enumerate(rows, 1))


def format_prediction(data: dict) -> str:
    return "\n".join([
        f"Предсказание: {data['prediction']} ({data['unit']})",
        f"Версия модели: {data['model_version']}",
    ])
