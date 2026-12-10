from __future__ import annotations

import argparse
import ctypes
import http.client
import logging
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path

# 入力ファイル起因の失敗。トレースバックではなく 1 行で返す。
_EXIT_INPUT_ERROR = 2
# preferred に加え preferred+1 .. preferred+34。
_PORT_SCAN_SPAN = 35
_PORT_MAX = 65535


def _port_arg(text: str) -> int:
    """argparse type: a TCP port in 1..65535 (0 would print an unusable URL)."""
    port = int(text)
    if not 1 <= port <= _PORT_MAX:
        raise argparse.ArgumentTypeError(f"port must be 1-{_PORT_MAX}: {text}")
    return port


def _pick_free_port(preferred: int) -> int:
    """Return ``preferred`` or the next free loopback port in a 35-wide window.

    Args:
        preferred: First port to try.

    Returns:
        A port that accepted a bind on ``127.0.0.1``.

    Raises:
        OSError: If every port in the window is busy or invalid.
    """
    last_error: OSError | None = None
    # 65535 を超えると bind が OverflowError になるので窓を切り詰める。
    last_port = min(preferred + _PORT_SCAN_SPAN - 1, _PORT_MAX)
    for port in range(preferred, last_port + 1):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", port))
        except OSError as exc:
            last_error = exc
            continue
        return port
    raise OSError(f"no free port in {preferred}..{last_port}") from last_error


def _frozen_without_mode(args: argparse.Namespace) -> bool:
    """True when a frozen EXE was started with no mode flag (double-click)."""
    from model_genome.paths import is_frozen

    if not is_frozen():
        return False
    return not (args.version or args.analyze or args.compare or args.serve)


def _notify_startup_error(args: argparse.Namespace, message: str) -> None:
    """Surface a fatal startup error when launched via double-click."""
    if not _frozen_without_mode(args):
        return
    # --noconsole EXE では stdin/stderr が存在しないため MessageBox で知らせる。
    if sys.platform == "win32" and sys.stdin is None:
        try:
            ctypes.windll.user32.MessageBoxW(0, message, "Model-Genome 起動エラー", 0x10)
            return
        except (AttributeError, OSError):
            _logger.warning("startup error dialog failed: %s", message, exc_info=True)
            return
    try:
        input("Enter で閉じます…")
    except (EOFError, RuntimeError):
        return


_LOADING_HTML = """<!DOCTYPE html>
<html lang="ja">
<head><meta charset="utf-8" /><title>Model-Genome</title>
<style>
body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
background:#080c14;color:#f1f5f9;font-family:"Segoe UI",system-ui,sans-serif;}
.box{text-align:center;padding:28px 36px;border:1px solid rgba(0,212,255,.3);
border-radius:12px;background:#0f172a;}
h1{margin:0 0 8px;font-size:1.3rem;color:#00d4ff;letter-spacing:.04em;}
p{margin:0;color:#94a3b8;font-size:.9rem;}
</style></head>
<body><div class="box"><h1>Model-Genome</h1><p>静的解析エンジンを起動しています…</p></div></body>
</html>"""


_logger = logging.getLogger("model_genome.cli")
# MessageBoxW: MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_TOPMOST。既定は「いいえ」（誤って閉じない）。
_MB_CLOSE_CONFIRM = 0x4 | 0x30 | 0x100 | 0x40000
_IDYES = 6
_CLOSE_CONFIRM_TEXT = (
    "Stage 2 厳密検証が実行中です。\n"
    "ウィンドウを閉じるとジョブは中断され、結果は保存されません。\n\n"
    "終了しますか？"
)


def _ask_close_during_job() -> bool:
    """Return True when the user agrees to close while a Stage 2 job is running."""
    if sys.platform != "win32":
        return True
    try:
        answer = ctypes.windll.user32.MessageBoxW(0, _CLOSE_CONFIRM_TEXT, "Model-Genome", _MB_CLOSE_CONFIRM)
    except (AttributeError, OSError):
        _logger.warning("close confirmation dialog failed; closing anyway", exc_info=True)
        return True
    return answer == _IDYES


def _decide_close(
    active: list[str],
    *,
    requested_by_api: bool,
    ask: Callable[[], bool],
    cancel_all: Callable[[], list[str]],
) -> bool:
    """Decide whether the window may close. False keeps the window open.

    Closing runs ``os._exit(0)``, which kills a daemon Stage 2 thread with no
    record. Ask first, and log either way so a vanished window is traceable.
    """
    if not active:
        _logger.info("window closing (no active Stage 2 job, by_api=%s)", requested_by_api)
        return True
    if not requested_by_api and not ask():
        _logger.info("window close declined by user; Stage 2 jobs keep running: %s", active)
        return False
    cancelled = cancel_all()
    _logger.warning("window closing during Stage 2; cancelled jobs: %s (by_api=%s)", cancelled, requested_by_api)
    return True


def _wait_server_ready(url: str, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    probe = f"{url.rstrip('/')}/api/version"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(probe, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except (OSError, http.client.HTTPException):
            # 起動途中の接続拒否・切断・タイムアウトは「まだ準備中」。期限まで待ち直す。
            time.sleep(0.15)
    return False


def _serve_in_window(app, port: int, version: str) -> None:
    """Host FastAPI in a background thread and show the UI in a native WebView2 window.

    Closing the window automatically stops uvicorn and exits the process cleanly.
    """
    import uvicorn
    import webview  # type: ignore

    from model_genome.broker.app import register_shutdown_hook

    url = f"http://127.0.0.1:{port}/"
    config = uvicorn.Config(app, host="127.0.0.1", port=port, reload=False, log_config=None)
    server = uvicorn.Server(config)
    serving = threading.Thread(target=server.run, daemon=True)
    serving.start()

    window = webview.create_window(
        f"Model-Genome v{version}",
        html=_LOADING_HTML,
        width=1380,
        height=860,
        min_size=(960, 640),
        background_color="#080c14",
    )

    from model_genome.applog import disable_crash_dump, shutdown_logging
    from model_genome.scan.jobs import active_jobs, cancel_all_active

    close_state = {"by_api": False, "destroying": False}

    def _request_close() -> None:
        # /api/shutdown は Timer スレッドから来る。連打されても destroy は 1 回だけにする。
        if close_state["destroying"]:
            _logger.info("shutdown already in progress; ignoring repeated request")
            return
        close_state["by_api"] = True
        close_state["destroying"] = True
        server.should_exit = True
        disable_crash_dump()
        try:
            window.destroy()
        except Exception:
            # 失敗したら再試行できるよう戻す。ウィンドウは開いたまま残る。
            close_state["destroying"] = False
            _logger.warning("window.destroy failed during /api/shutdown", exc_info=True)

    def _on_closing() -> bool:
        allowed = _decide_close(
            active_jobs(),
            requested_by_api=close_state["by_api"],
            ask=_ask_close_during_job,
            cancel_all=cancel_all_active,
        )
        if allowed:
            disable_crash_dump()
        return allowed

    window.events.closing += _on_closing
    register_shutdown_hook(_request_close)

    def _boot() -> None:
        if _wait_server_ready(url):
            window.load_url(url)
        else:
            window.load_html(
                _LOADING_HTML.replace(
                    "静的解析エンジンを起動しています…",
                    "バックエンドの起動がタイムアウトしました。ウィンドウを閉じて再起動してください。",
                )
            )

    started_ok = False
    try:
        # private_mode=True keeps dist/ clean without creating WebView2 cache folders beside the EXE.
        webview.start(_boot, gui="edgechromium", private_mode=True)
        started_ok = True
        # WebView2 の後始末で出る無害な COM 例外を crash log に「致命的例外」として残さない。
        disable_crash_dump()
    finally:
        register_shutdown_hook(None)
        server.should_exit = True
        serving.join(timeout=2.0)
    if started_ok:
        _logger.info("webview loop ended; exiting process (active Stage 2 jobs: %s)", active_jobs())
        # os._exit は atexit もログのフラッシュも飛ばす。先に書き出す。
        shutdown_logging()
        # ウィンドウを閉じた時点で裏プロセスが絶対に残らないよう確実に終了する。
        os._exit(0)


def _serve(args: argparse.Namespace) -> None:
    """Listen on loopback and open either the dedicated app window or browser."""
    import uvicorn

    from model_genome.applog import setup_logging

    # 常駐モードだけ永続ログを張る。--noconsole EXE では stderr が捨てられるため。
    log_file = setup_logging()

    from model_genome.broker.app import app, register_shutdown_hook
    from model_genome.paths import ensure_models_dir
    from model_genome.version import __version__

    try:
        models = ensure_models_dir()
        port = _pick_free_port(args.port)
    except OSError as exc:
        msg = f"model-genome: serve failed: {exc}"
        print(msg, file=sys.stderr)
        _logger.error(msg)
        _notify_startup_error(args, msg)
        raise SystemExit(1) from exc

    url = f"http://127.0.0.1:{port}/"
    print(f"Model-Genome v{__version__}")
    print(f"URL: {url}")
    print(f"Models dir: {models}")
    if log_file is not None:
        print(f"Log: {log_file}")
    _logger.info("serve url=%s models=%s", url, models)

    use_window = (not args.no_browser) and (not args.browser)
    if use_window:
        try:
            _serve_in_window(app, port, __version__)
            return
        except Exception as exc:
            # WebView2 ランタイム欠損などの環境のみ外部ブラウザへフォールバック。
            _logger.warning("window mode unavailable; falling back to browser", exc_info=True)
            print(f"model-genome: window mode unavailable ({exc}); falling back to browser", file=sys.stderr)

    if not args.no_browser:
        timer = threading.Timer(0.8, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, reload=False, log_config=None)
    server = uvicorn.Server(config)
    register_shutdown_hook(lambda: setattr(server, "should_exit", True))
    try:
        server.run()
    finally:
        register_shutdown_hook(None)


def _configure_utf8_stdio() -> None:
    # --noconsole EXE では sys.stdout / sys.stderr が None。print や logger が落ちないよう devnull を張る。
    # プロセス終了まで標準出力として使い続けるため、with で閉じてはいけない。
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(prog="model-genome")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI broker")
    parser.add_argument("--port", type=_port_arg, default=8765)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Run headless without opening the app window or browser",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open in the external default web browser instead of the app window",
    )
    parser.add_argument("--analyze", metavar="PATH", help="Run one-shot static analysis")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("PATH_A", "PATH_B"),
        help="Compare two model files and print ModelCompareResult JSON",
    )
    parser.add_argument("--enroll", metavar="PATH", help="Enroll GGUF into local reference DB")
    parser.add_argument("--name", metavar="MODEL_ID", help="Model ID for --enroll")
    parser.add_argument("--repo", metavar="REPO", default="", help="Optional repo URL for --enroll")
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Full tensor blake2b budget for --enroll (default: Stage-1 cap)",
    )
    parser.add_argument("--out-json", metavar="PATH", help="Write JSON report path for --analyze / --compare")
    parser.add_argument("--out-html", metavar="PATH", help="Write self-contained HTML report")
    args = parser.parse_args()
    if args.version:
        from model_genome.version import __version__

        print(__version__)
        return
    if args.enroll:
        import json

        from model_genome.references.store import enroll_model

        if not args.name:
            print("model-genome: --enroll requires --name MODEL_ID", file=sys.stderr)
            raise SystemExit(_EXIT_INPUT_ERROR)
        try:
            result = enroll_model(args.enroll, args.name, repo=args.repo or "", deep=args.deep)
        except (ValueError, OSError) as exc:
            print(f"model-genome: enroll failed: {exc}", file=sys.stderr)
            raise SystemExit(_EXIT_INPUT_ERROR) from exc
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.analyze:
        import json

        from model_genome.paths import resolve_model_path
        from model_genome.scan.pipeline import analyze_path

        try:
            target = resolve_model_path(args.analyze)
            report = analyze_path(str(target))
            from model_genome.history import record_analysis
            from model_genome.report_export import render_analysis_html

            record_analysis(report, path=str(target))
        except (ValueError, OSError) as exc:
            print(f"model-genome: analyze failed: {exc}", file=sys.stderr)
            raise SystemExit(_EXIT_INPUT_ERROR) from exc
        from model_genome.jsonstore import finite_json

        payload = json.dumps(finite_json(report.model_dump()), indent=2, ensure_ascii=False, allow_nan=False)
        if args.out_json:
            Path(args.out_json).write_text(payload + "\n", encoding="utf-8")
        if args.out_html:
            Path(args.out_html).write_text(render_analysis_html(report), encoding="utf-8")
        print(payload)
        return
    if args.compare:
        import json

        from model_genome.paths import resolve_model_path
        from model_genome.scan.compare import compare_models

        path_a, path_b = args.compare
        try:
            res_a = resolve_model_path(path_a)
            res_b = resolve_model_path(path_b)
            result = compare_models(str(res_a), str(res_b))
            from model_genome.history import record_compare
            from model_genome.report_export import render_compare_html

            record_compare(result, path_a=str(res_a), path_b=str(res_b))
        except (ValueError, OSError) as exc:
            print(f"model-genome: compare failed: {exc}", file=sys.stderr)
            raise SystemExit(_EXIT_INPUT_ERROR) from exc
        from model_genome.jsonstore import finite_json

        payload = json.dumps(finite_json(result.model_dump()), indent=2, ensure_ascii=False, allow_nan=False)
        if args.out_json:
            Path(args.out_json).write_text(payload + "\n", encoding="utf-8")
        if args.out_html:
            Path(args.out_html).write_text(render_compare_html(result), encoding="utf-8")
        print(payload)
        return
    if args.serve or _frozen_without_mode(args):
        try:
            _serve(args)
        except SystemExit:
            raise
        except Exception as exc:
            traceback.print_exc()
            _logger.exception("serve failed")
            _notify_startup_error(args, f"起動に失敗しました:\n{exc}")
            raise SystemExit(1) from exc
        return
    parser.print_help()


if __name__ == "__main__":
    main()
