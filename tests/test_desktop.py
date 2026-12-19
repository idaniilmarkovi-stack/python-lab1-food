"""Тесты окна и клиента: сеть не нужна."""
import ast
from pathlib import Path

import pytest

from src.desktop import render
from src.desktop.client import ApiClient, ApiError

DESKTOP = Path(__file__).resolve().parents[1] / "src" / "desktop"
FORBIDDEN = {"pandas", "sklearn", "joblib"}


def imported_modules(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


@pytest.mark.parametrize("path", sorted(DESKTOP.glob("*.py")), ids=lambda p: p.name)
def test_desktop_has_no_data_science_imports(path):
    """В окне нет pandas, sklearn, joblib и модулей src.api: вся логика живёт в сервисе."""
    for name in imported_modules(path):
        assert name.split(".")[0] not in FORBIDDEN, f"{path.name} импортирует {name}"
        assert not name.startswith("src.api"), f"{path.name} импортирует {name}"


def test_client_reports_unavailable_server():
    client = ApiClient("http://127.0.0.1:1")          # порт 1 никто не слушает
    with pytest.raises(ApiError) as error:
        client.health()
    assert "http://127.0.0.1:1" in str(error.value)   # сообщение называет адрес
    assert "README" in str(error.value)               # и говорит, где взять команду запуска


def test_client_reports_bad_address():
    with pytest.raises(ApiError) as error:
        ApiClient("htp://nonsense").health()
    assert "API_URL" in str(error.value)


def test_client_reads_default_url_from_environment(monkeypatch):
    monkeypatch.setenv("API_URL", "http://example.test:9000/")
    assert ApiClient().base_url == "http://example.test:9000"


def test_render_does_not_change_values():
    text = render.format_prediction({"prediction": 38.4, "unit": "г или мл", "model_version": "v1"})
    assert "38.4" in text and "г или мл" in text
    stats = render.format_stats({"group": "Candy", "records": 88871, "median": 30.0, "mean": 30.49,
                                 "missing_pct": 1.54})
    assert "88871" in stats and "30.49" in stats and "1.54" in stats
