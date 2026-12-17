"""Build dist/Model-Genome.exe and seed the external models directory.

Run from a checkout::

    python scripts/build_exe.py

PyInstaller is invoked as ``sys.executable -m PyInstaller`` so the build
uses the same interpreter that can import ``model_genome``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# uvicorn / anyio はプロトコル実装を実行時に選ぶ。静的解析では拾えない。
_HIDDEN_IMPORTS = (
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "pydantic",
    "anyio._backends._asyncio",
    "clr",
    "pythonnet",
    "clr_loader",
    "proxy_tools",
)

# 検査経路では使わない。入れると EXE が肥大し起動が遅くなる。
_EXCLUDES = (
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "theta",
    "diffusers",
    "transformers",
    "safetensors",
    "pyarrow",
    "huggingface_hub",
    "sklearn",
    "imageio",
    "yt_dlp",
    "lxml",
    "pytest",
    "IPython",
    "matplotlib",
    "scipy",
    "pandas",
    "numpy",
    "cv2",
    "PIL",
    "tkinter",
)

_MODELS_README = """\
このフォルダは、分析エンジン用モデル（Weight Space Labs: Theta）の配置先です。
※分析対象（検査したい GGUF / safetensors）は画面の「📂 ファイル選択」から任意の場所を選んでください。
画面左サイドバーの「⚙ 設定」から Theta（200M / 1B / 3B）を選択してダウンロード・配置・削除できます（自動ダウンロードは行いません）。

Theta を有効化する場合の配置構成（例: weightspacelabs/theta-1B）:
  models/
    theta-1B/                        (または theta-200M / theta-3B)
      model/
        config.json
        model.safetensors
      preprocessing/
        lape.safetensors
        lape_config.json
        lape_index.json
      population.parquet             (weightspacelabs/theta-embeddings より)

未配置でも Tier 1 静的検査（DNA 鑑定・セキュリティ検査・MoE 分析・2 モデル比較）はそのまま動作します。
"""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _pyinstaller_command(repo: Path) -> list[str]:
    """Build the PyInstaller argv. Data paths use the Windows ``;`` separator."""
    work = repo / "build" / "pyinstaller"
    sep = ";"
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--noconsole",
        "--name",
        "Model-Genome",
        "--clean",
        "--noconfirm",
        "--distpath",
        str(repo / "dist"),
        "--workpath",
        str(work),
        "--specpath",
        str(work),
        # launcher.py は scripts/ にある。パッケージ本体はリポジトリ直下。
        "--paths",
        str(repo),
        "--add-data",
        f"{repo / 'web'}{sep}web",
        "--add-data",
        f"{repo / 'data' / 'references'}{sep}data/references",
        "--add-data",
        f"{repo / 'pyproject.toml'}{sep}.",
        "--add-data",
        f"{repo / 'LICENSE'}{sep}.",
        "--copy-metadata",
        "jinja2",
        # EXE 本体は torch / theta / pyarrow を除外したまま。外部 Python がこのスクリプトを実行する。
        "--add-data",
        f"{repo / 'model_genome' / 'theta' / 'worker.py'}{sep}model_genome/theta",
    ]
    for module_name in _HIDDEN_IMPORTS:
        command.extend(["--hidden-import", module_name])
    for module_name in _EXCLUDES:
        command.extend(["--exclude-module", module_name])
    # 関数内 import（解析・ブローカー）と pywebview（WebView2 DLL含む）を EXE から落とさない。
    command.extend(["--collect-submodules", "model_genome"])
    command.extend(["--collect-all", "webview"])
    command.append(str(repo / "scripts" / "launcher.py"))
    return command


def _seed_models_dirs(repo: Path) -> None:
    """Create dist/models (with a Japanese placement note) and the dev models dir."""
    dist_models = repo / "dist" / "models"
    dist_models.mkdir(parents=True, exist_ok=True)
    (dist_models / "README.txt").write_text(_MODELS_README, encoding="utf-8")
    (repo / "models").mkdir(parents=True, exist_ok=True)


def main() -> int:
    """Run PyInstaller, then ensure the external models folders exist.

    Returns:
        Process status code. Non-zero when PyInstaller fails.
    """
    repo = _repo_root()
    (repo / "build" / "pyinstaller").mkdir(parents=True, exist_ok=True)
    command = _pyinstaller_command(repo)
    completed = subprocess.run(command, cwd=repo, check=False)
    if completed.returncode != 0:
        return completed.returncode
    _seed_models_dirs(repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
