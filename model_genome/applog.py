"""Persistent application log under ``models_dir()``.

The ``--noconsole`` EXE discards stderr, so without this file a Stage 2 failure,
an uncaught thread exception, or a native crash leaves no trace at all.
"""
from __future__ import annotations

import faulthandler
import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType
from typing import TextIO

from model_genome.paths import ensure_models_dir, is_frozen

LOG_FILE_NAME = "model-genome.log"
# faulthandler は生の fd に書く。回転中の本ログと同じファイルを開くと Windows では rename が失敗する。
CRASH_FILE_NAME = "model-genome-crash.log"
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUP_COUNT = 2
_FORMAT = "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s"
# 800ms ポーリングのアクセスログで 2MiB がすぐ回らないよう、uvicorn.access は警告以上だけ残す。
_QUIET_LOGGERS = ("uvicorn.access",)

_lock = threading.Lock()
_handler: RotatingFileHandler | None = None
_crash_stream: TextIO | None = None


def log_path() -> Path:
    """Return the rotating application log path."""
    return ensure_models_dir() / LOG_FILE_NAME


def crash_log_path() -> Path:
    """Return the faulthandler dump path (native crash stacks)."""
    return ensure_models_dir() / CRASH_FILE_NAME


def _rotate_crash_log(path: Path) -> None:
    """Keep the crash file bounded. Runs before the fd is opened, so rename is safe."""
    try:
        if path.is_file() and path.stat().st_size > LOG_MAX_BYTES:
            backup = path.with_name(path.name + ".1")
            backup.unlink(missing_ok=True)
            path.rename(backup)
    except OSError:
        logging.getLogger(__name__).warning("could not rotate crash log %s", path, exc_info=True)


def _excepthook(
    exc_type: type[BaseException],
    exc: BaseException,
    tb: TracebackType | None,
) -> None:
    logging.getLogger("model_genome.uncaught").critical(
        "uncaught exception in main thread", exc_info=(exc_type, exc, tb)
    )
    sys.__excepthook__(exc_type, exc, tb)


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread is not None else "?"
    logging.getLogger("model_genome.uncaught").critical(
        "uncaught exception in thread %s",
        name,
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )
    threading.__excepthook__(args)


def setup_logging(*, level: int = logging.INFO) -> Path | None:
    """Attach the rotating file log, exception hooks, and faulthandler once.

    Safe to call more than once. When the models directory is not writable,
    logging stays on stderr and the app keeps running.

    Args:
        level: Root logger level for the file handler.

    Returns:
        The log file path, or None when the file could not be opened.
    """
    global _handler, _crash_stream
    with _lock:
        if _handler is not None:
            return Path(_handler.baseFilename)
        try:
            path = log_path()
            handler = RotatingFileHandler(
                path,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"model-genome: file log unavailable: {exc}", file=sys.stderr)
            return None
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler.setLevel(level)
        root = logging.getLogger()
        root.addHandler(handler)
        if root.level == logging.NOTSET or root.level > level:
            root.setLevel(level)
        for name in _QUIET_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
        _handler = handler

        sys.excepthook = _excepthook
        threading.excepthook = _thread_excepthook
        crash_path = crash_log_path()
        _rotate_crash_log(crash_path)
        try:
            # 生存期間中ずっと開いたまま。faulthandler はクラッシュ時にこの fd へ直接書く。
            _crash_stream = open(crash_path, "a", encoding="utf-8")  # noqa: SIM115
            faulthandler.enable(file=_crash_stream, all_threads=True)
        except (OSError, RuntimeError, ValueError):
            logging.getLogger(__name__).warning("faulthandler not enabled", exc_info=True)
            crash_path = None

    from model_genome.version import __version__

    logging.getLogger(__name__).info(
        "start Model-Genome v%s pid=%s python=%s frozen=%s argv=%s crash_log=%s",
        __version__,
        os.getpid(),
        sys.version.split()[0],
        is_frozen(),
        sys.argv[1:],
        crash_path,
    )
    return path


def teardown_logging() -> None:
    """Detach everything ``setup_logging`` installed. Tests use this to isolate runs."""
    global _handler, _crash_stream
    with _lock:
        if _handler is not None:
            logging.getLogger().removeHandler(_handler)
            _handler.close()
            _handler = None
        if faulthandler.is_enabled():
            faulthandler.disable()
        if _crash_stream is not None:
            _crash_stream.close()
            _crash_stream = None
        if sys.excepthook is _excepthook:
            sys.excepthook = sys.__excepthook__
        if threading.excepthook is _thread_excepthook:
            threading.excepthook = threading.__excepthook__


def disable_crash_dump() -> None:
    """Stop faulthandler before the WebView2 window is torn down.

    On Windows faulthandler installs a vectored exception handler that also
    dumps *handled* exceptions. Closing WebView2 raises a harmless COM
    ``RPC_E_DISCONNECTED`` (0x80010108), which otherwise fills
    ``model-genome-crash.log`` with a fake "fatal exception" on every exit.
    """
    if faulthandler.is_enabled():
        faulthandler.disable()
    stream = _crash_stream
    if stream is not None:
        try:
            stream.flush()
        except (OSError, ValueError):
            pass


def shutdown_logging() -> None:
    """Flush the file log before ``os._exit``, which skips atexit handlers."""
    handler = _handler
    if handler is not None:
        try:
            handler.flush()
        except (OSError, ValueError):
            pass
    stream = _crash_stream
    if stream is not None:
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
