"""Native Windows file dialog for choosing a model weight.

The PyInstaller build excludes tkinter, so the picker calls
``comdlg32.GetOpenFileNameW`` and nothing else.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path

from model_genome.paths import list_model_files, models_dir

logger = logging.getLogger(__name__)

# GetOpenFileNameW の Flags。ダイアログがプロセスの cwd を変えると相対パスが壊れる。
OFN_HIDEREADONLY = 0x00000004
OFN_NOCHANGEDIR = 0x00000008
OFN_PATHMUSTEXIST = 0x00000800
OFN_FILEMUSTEXIST = 0x00001000
OFN_EXPLORER = 0x00080000
_OFN_FLAGS = (
    OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER | OFN_HIDEREADONLY
)

# 長いパス（\\?\ を含む）でも切り捨てない。MAX_PATH では 24GB 級の深い配置が落ちる。
_FILE_BUFFER_CHARS = 32768

# フィルタは項目ごとに NUL、末尾は二重 NUL。ctypes が終端 NUL を足しても解析はそこで止まる。
_MODEL_FILTER = (
    "LLM モデル (*.gguf;*.safetensors;*.pt;*.bin;*.pth;*.ckpt)\0"
    "*.gguf;*.safetensors;*.pt;*.bin;*.pth;*.ckpt\0"
    "GGUF ファイル (*.gguf)\0"
    "*.gguf\0"
    "すべてのファイル (*.*)\0"
    "*.*\0"
    "\0"
)

# models/ が空のときの初期フォルダ。開発機の固定パスはソースに置かない。
_DIALOG_DIR_ENV = "MODEL_GENOME_DIALOG_DIR"


class OPENFILENAMEW(ctypes.Structure):
    """Win32 ``OPENFILENAMEW`` with MSVC default alignment.

    ``_pack_`` を付けると 64bit のポインタ境界パディングが潰れ、
    ``lStructSize`` が Windows の期待とずれて ``CDERR_STRUCTSIZE`` になる。
    フル構造（``FlagsEx`` まで）は 64bit で 152 バイト、32bit で 88 バイト。
    """

    _fields_ = [
        ("lStructSize", ctypes.c_uint32),
        ("hwndOwner", ctypes.c_void_p),
        ("hInstance", ctypes.c_void_p),
        ("lpstrFilter", ctypes.c_void_p),
        ("lpstrCustomFilter", ctypes.c_void_p),
        ("nMaxCustFilter", ctypes.c_uint32),
        ("nFilterIndex", ctypes.c_uint32),
        ("lpstrFile", ctypes.c_void_p),
        ("nMaxFile", ctypes.c_uint32),
        ("lpstrFileTitle", ctypes.c_void_p),
        ("nMaxFileTitle", ctypes.c_uint32),
        ("lpstrInitialDir", ctypes.c_wchar_p),
        ("lpstrTitle", ctypes.c_wchar_p),
        ("Flags", ctypes.c_uint32),
        ("nFileOffset", ctypes.c_uint16),
        ("nFileExtension", ctypes.c_uint16),
        ("lpstrDefExt", ctypes.c_wchar_p),
        ("lCustData", ctypes.c_void_p),
        ("lpfnHook", ctypes.c_void_p),
        ("lpTemplateName", ctypes.c_wchar_p),
        ("pvReserved", ctypes.c_void_p),
        ("dwReserved", ctypes.c_uint32),
        ("FlagsEx", ctypes.c_uint32),
    ]


def _stat_kind(path: Path) -> str | None:
    """Return ``file`` or ``dir`` when ``path`` can be stated, else None."""
    try:
        if path.is_file():
            return "file"
        if path.is_dir():
            return "dir"
    except OSError:
        logger.warning("cannot stat dialog start path: %s", path, exc_info=True)
    return None


def _fallback_dialog_dir() -> Path | None:
    """Return ``MODEL_GENOME_DIALOG_DIR`` when set, else None."""
    raw = os.environ.get(_DIALOG_DIR_ENV, "").strip()
    if not raw:
        return None
    return Path(raw)


def _models_have_weights() -> bool:
    """Return True when the configured models directory already holds a weight file.

    ``list_model_files`` creates a missing directory. Call this only after
    ``models_dir()`` is known to exist, so opening the dialog does not mkdir.
    """
    try:
        return bool(list_model_files(limit=1))
    except OSError:
        logger.warning("cannot list model files in %s", models_dir(), exc_info=True)
        return False


def _resolve_initial_dir(initial_dir: str | None) -> str | None:
    """Pick a directory the dialog can open.

    Args:
        initial_dir: Caller hint. A file uses its parent. A directory is used
            as given. Anything missing falls through.

    Returns:
        An existing directory path, or None when nothing on disk qualifies.
    """
    raw = (initial_dir or "").strip()
    if raw:
        kind = _stat_kind(Path(raw))
        if kind == "file":
            return str(Path(raw).parent)
        if kind == "dir":
            return raw

    weights = models_dir()
    weights_exists = _stat_kind(weights) == "dir"
    if weights_exists and _models_have_weights():
        return str(weights)
    fallback = _fallback_dialog_dir()
    if fallback is not None and _stat_kind(fallback) == "dir":
        return str(fallback)
    if weights_exists:
        return str(weights)
    return None


def _get_open_file_name(initial_dir: str | None, title: str) -> str | None:
    """Show the common-item dialog and return the chosen path.

    Raises:
        RuntimeError: ``CommDlgExtendedError`` reported a failure. Cancel is not an error.
    """
    comdlg32 = ctypes.windll.comdlg32
    comdlg32.GetOpenFileNameW.argtypes = [ctypes.POINTER(OPENFILENAMEW)]
    comdlg32.GetOpenFileNameW.restype = ctypes.c_int
    comdlg32.CommDlgExtendedError.argtypes = []
    comdlg32.CommDlgExtendedError.restype = ctypes.c_uint32

    # 埋め込み NUL を含むフィルタと出力バッファは c_void_p + addressof で渡す。
    # c_wchar_p へ直接代入すると最初の NUL で切れたり読み取り専用コピーになる。
    filter_buffer = ctypes.create_unicode_buffer(_MODEL_FILTER)
    file_buffer = ctypes.create_unicode_buffer(_FILE_BUFFER_CHARS)
    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.lpstrFilter = ctypes.addressof(filter_buffer)
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.addressof(file_buffer)
    ofn.nMaxFile = _FILE_BUFFER_CHARS
    ofn.lpstrInitialDir = initial_dir
    ofn.lpstrTitle = title
    ofn.Flags = _OFN_FLAGS

    if comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
        selected = file_buffer.value
        return selected or None
    err = int(comdlg32.CommDlgExtendedError())
    if err == 0:
        return None
    raise RuntimeError(f"file dialog failed: code=0x{err:x}")


def _pick_via_webview(initial_dir: str | None) -> tuple[bool, str | None]:
    """Use the active pywebview window dialog when running inside our app window.

    Returns ``(handled, selected_path)``. Keeping the dialog parented to the
    WebView2 window prevents it from opening behind the app window.
    """
    try:
        import webview  # type: ignore
    except ImportError:
        return False, None
    windows = list(getattr(webview, "windows", ()) or ())
    if not windows:
        return False, None
    win = windows[0]
    dialog_kind = getattr(getattr(webview, "FileDialog", None), "OPEN", None)
    if dialog_kind is None:
        dialog_kind = getattr(webview, "OPEN_DIALOG", 10)
    file_types = (
        "LLM モデル (*.gguf;*.safetensors;*.pt;*.bin;*.pth;*.ckpt)",
        "GGUF ファイル (*.gguf)",
        "すべてのファイル (*.*)",
    )
    try:
        picked = win.create_file_dialog(
            dialog_kind,
            directory=initial_dir or "",
            allow_multiple=False,
            file_types=file_types,
        )
    except Exception:
        logger.warning("pywebview file dialog failed, falling back to Win32", exc_info=True)
        return False, None
    if not picked:
        return True, None
    if isinstance(picked, (list, tuple)):
        return True, str(picked[0]) if picked else None
    return True, str(picked)


def pick_model_file(*, initial_dir: str | None = None, title: str = "分析対象モデルを選択") -> str | None:
    """Open a native file dialog and return the selected model path.

    Args:
        initial_dir: File or directory to start in. Missing paths fall back
            to the models directory, then ``H:\\Strata-data\\models``.
        title: Dialog caption.

    Returns:
        The selected path, or None when the user cancels.

    Raises:
        NotImplementedError: The process is not running on Windows.
        RuntimeError: The common-dialog call failed. Cancel is not a failure.
    """
    resolved = _resolve_initial_dir(initial_dir)
    handled, picked = _pick_via_webview(resolved)
    if handled:
        return picked
    if sys.platform != "win32":
        raise NotImplementedError("native file dialog is only supported on Windows")
    return _get_open_file_name(resolved, title)
