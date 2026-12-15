"""Общие вспомогательные функции работы 3: сохранение таблиц, рисунков и сведений о версиях."""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg


def save_table(df: pd.DataFrame, folder: Path, name: str, index: bool = False) -> Path:
    """Таблица блокнота -> <folder>/<name>.csv (utf-8-sig: открывается в Excel без перекодировки)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def save_json(obj, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return path


def save_fig(fig, name: str) -> Path:
    cfg.PLOTS.mkdir(parents=True, exist_ok=True)
    path = cfg.PLOTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def versions() -> dict:
    import matplotlib
    import scipy
    import sklearn
    out = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
           "matplotlib": matplotlib.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    try:
        import statsmodels
        out["statsmodels"] = statsmodels.__version__
    except ImportError:  # pragma: no cover
        out["statsmodels"] = "не установлен"
    return out
