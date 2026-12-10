from __future__ import annotations

import re
from importlib import metadata

from model_genome.paths import pyproject_path


def _read_pyproject_version() -> str | None:
    # 凍結 EXE では同梱 pyproject.toml（_MEIPASS 直下）を読む。
    pyproject = pyproject_path()
    if not pyproject.is_file():
        return None
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else None


def get_version() -> str:
    v = _read_pyproject_version()
    if v:
        return v
    try:
        return metadata.version("model-genome")
    except metadata.PackageNotFoundError:
        return "0.0.0"


__version__ = get_version()
