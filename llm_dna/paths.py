"""Path layout for a source checkout and a frozen PyInstaller EXE.

The bundle (web UI, reference JSON, pyproject.toml) lives inside the EXE.
Model weights stay outside, next to the executable, so they are not packed
into the binary.
"""
from __future__ import annotations

import logging
import os
import re
import stat
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# 一覧に出す重みファイル。README などの案内文は対象外。
_MODEL_SUFFIXES = frozenset({".gguf", ".safetensors", ".pt", ".bin", ".pth", ".ckpt"})
# \\?\C:\... はローカルドライブの長パス表記なので許す。\\?\UNC\ や \\.\ デバイスは許さない。
_LOCAL_EXTENDED_RE = re.compile(r"^[\\/]{2}\?[\\/][A-Za-z]:[\\/]")


def is_frozen() -> bool:
    """Return True when running from a PyInstaller bundle.

    ``sys.frozen`` alone is set by other freezers. ``_MEIPASS`` is the
    extracted bundle directory PyInstaller actually uses.
    """
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_root() -> Path:
    """Return the directory that holds bundled read-only assets."""
    if is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[1]


def app_root() -> Path:
    """Return the directory that holds the EXE or the source checkout."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def models_dir() -> Path:
    """Return the external directory where weight files are placed.

    ``LLM_DNA_MODELS_DIR`` overrides the default (next to the EXE, or
    ``<repo>/models`` during development).
    """
    override = os.environ.get("LLM_DNA_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    return app_root() / "models"


def ensure_models_dir() -> Path:
    """Create the models directory if needed and return it.

    Raises:
        OSError: If the directory cannot be created.
    """
    path = models_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def web_dir() -> Path:
    """Return the bundled static web UI directory."""
    return bundle_root() / "web"


def references_dir() -> Path:
    """Return the bundled reference-data directory."""
    return bundle_root() / "data" / "references"


def pyproject_path() -> Path:
    """Return the bundled or source ``pyproject.toml`` used for the version."""
    return bundle_root() / "pyproject.toml"


def is_network_path(raw: str) -> bool:
    """True for UNC shares and device namespaces (``\\\\host\\share``, ``//host/share``, ``\\\\.\\``)."""
    text = raw.strip()
    if text[:2] not in ("\\\\", "//", "\\/", "/\\"):
        return False
    return not _LOCAL_EXTENDED_RE.match(text)


def resolve_model_path(raw: str) -> Path:
    """Resolve a model path, keeping relative paths inside the models directory.

    Absolute paths are returned as given so existing callers can still point
    at any local file. A relative path is resolved under ``models_dir()``.

    Args:
        raw: Path string from the API.

    Returns:
        The absolute input, or the resolved path inside the models directory.

    Raises:
        ValueError: If a relative path escapes the models directory via ``..``,
            or the path is a UNC / device path (``\\\\server\\share``, ``//server/share``).
    """
    if is_network_path(raw):
        # SMB を開くと NTLM 認証が外部ホストへ飛ぶ。解析対象はローカルファイルだけ。
        raise ValueError("UNC / network paths are not allowed")
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    base = models_dir().resolve()
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("path escapes models directory")
    return resolved


def _is_link_or_junction(path: Path) -> bool:
    """Return True for symlinks and Windows junctions (mount points).

    ``Path.is_symlink()`` and ``os.walk(followlinks=False)`` both treat a
    junction as a plain directory, so a junction loop would be walked until
    the path length limit.
    """
    try:
        info = path.lstat()
    except OSError:
        logger.warning("skip unreadable entry in models directory: %s", path, exc_info=True)
        return True
    if stat.S_ISLNK(info.st_mode):
        return True
    return getattr(info, "st_reparse_tag", None) == stat.IO_REPARSE_TAG_MOUNT_POINT


def _log_walk_error(exc: OSError) -> None:
    logger.warning("cannot scan part of models directory: %s", exc)


def list_model_files(limit: int = 200) -> list[dict[str, str | int]]:
    """List weight files under the models directory.

    Symlinks and junctions are not followed and not listed, so a link cycle
    cannot hang the scan and a link cannot point outside the directory.

    Args:
        limit: Maximum number of rows after sorting by relative path.

    Returns:
        File descriptors with ``name``, ``rel_path``, ``path``,
        ``size_bytes``, and ``ext``.
    """
    root = ensure_models_dir()
    scan_root = root.resolve()
    found: list[dict[str, str | int]] = []
    for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False, onerror=_log_walk_error):
        # followlinks=False でもディレクトリ項目自体は残り、junction は辿られる。明示的に落とす。
        dirnames[:] = [name for name in dirnames if not _is_link_or_junction(Path(dirpath) / name)]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.is_symlink() or path.suffix.lower() not in _MODEL_SUFFIXES:
                continue
            try:
                file_stat = path.lstat()
            except OSError:
                logger.warning("skip unreadable model file: %s", path, exc_info=True)
                continue
            if not stat.S_ISREG(file_stat.st_mode):
                continue
            try:
                rel_path = path.resolve().relative_to(scan_root).as_posix()
            except (OSError, ValueError):
                logger.warning("skip model file outside scan root: %s", path, exc_info=True)
                continue
            found.append(
                {
                    "name": path.name,
                    "rel_path": rel_path,
                    "path": str(path.resolve()),
                    "size_bytes": file_stat.st_size,
                    "ext": path.suffix.lower(),
                }
            )
    found.sort(key=lambda item: str(item["rel_path"]))
    if limit < 0:
        return []
    return found[:limit]
