from __future__ import annotations

import importlib.util
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from model_genome.paths import models_dir
from model_genome.schema.report import ThetaPanel
from model_genome.theta.prefs import get_active_variant
from model_genome.theta.worker import encode_and_match

_log = logging.getLogger(__name__)
_THETA_CANDIDATES = ("theta-3B", "theta-1B", "theta-200M")
_REASON_LIMIT = 500
# 凍結 EXE は sys.executable を探さない。別インタプリタに theta と pyarrow があるときだけ使う。
_THETA_PROBE_CODE = (
    "import importlib.util, sys; "
    "ok = importlib.util.find_spec('theta') is not None and "
    "importlib.util.find_spec('pyarrow') is not None; "
    "sys.exit(0 if ok else 1)"
)
_EXTERNAL_PY_LOCK = threading.Lock()
_EXTERNAL_PY_CHECKED = False
_EXTERNAL_PY_PATH: str | None = None
_STDERR_READ_CHARS = 8192
_STDERR_TAIL_CHARS = 64 * 1024
# 3B 変種でも CPU 符号化は十数分で終わる。これを超えたワーカーはハングとみなして止める。
_THETA_WORKER_TIMEOUT_S = 30 * 60
_STDERR_JOIN_TIMEOUT_S = 2.0


def _variant_search_order() -> tuple[str, ...]:
    active = get_active_variant()
    if active and active in _THETA_CANDIDATES:
        rest = tuple(v for v in _THETA_CANDIDATES if v != active)
        return (active,) + rest
    return _THETA_CANDIDATES


def inspect_variant_dir(mdir: Path, variant: str) -> dict[str, Any] | None:
    """Return install detail for ``models_dir/<variant>/`` (or None if missing)."""
    if not mdir.is_dir():
        return None
    has_weights = (mdir / "model" / "model.safetensors").is_file() or (mdir / "model.safetensors").is_file()
    has_lape = (mdir / "preprocessing" / "lape.safetensors").is_file() or (mdir / "lape.safetensors").is_file()
    has_pop = (mdir / "population.parquet").is_file()
    missing: list[str] = []
    if not has_weights:
        missing.append("model/model.safetensors")
    if not has_lape:
        missing.append("preprocessing/lape.safetensors")
    if not has_pop:
        missing.append("population.parquet")
    extra_ver = _read_model_meta(mdir)
    version_label = f"{variant} ({extra_ver})" if extra_ver else variant
    bytes_on_disk = 0
    for path in mdir.rglob("*"):
        if path.is_file():
            try:
                bytes_on_disk += path.stat().st_size
            except OSError:
                pass
    files_ready = has_weights and has_lape and has_pop
    label = (
        f"Theta ({version_label}) 配置済み"
        if files_ready
        else f"Theta ({version_label}) 未完了"
    )
    return {
        "root": mdir.parent if mdir.name == variant else mdir,
        "variant": variant,
        "model_version": version_label,
        "model_dir_exists": True,
        "model_safetensors": has_weights,
        "lape_safetensors": has_lape,
        "population_parquet": has_pop,
        "missing_files": missing,
        "files_ready": files_ready,
        "bytes_on_disk": bytes_on_disk,
        "display_label": label,
    }


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _wsl_theta_installed() -> bool:
    return importlib.util.find_spec("theta") is not None


def _no_window_kwargs() -> dict[str, int]:
    if os.name != "nt":
        return {}
    return {"creationflags": subprocess.CREATE_NO_WINDOW}


def reset_external_python_cache() -> None:
    """外部 Python の探索結果を捨てる。テストが環境変数を切り替えるときに使う。"""
    global _EXTERNAL_PY_CHECKED, _EXTERNAL_PY_PATH
    with _EXTERNAL_PY_LOCK:
        _EXTERNAL_PY_CHECKED = False
        _EXTERNAL_PY_PATH = None


def _is_current_executable(candidate: str) -> bool:
    """今のプロセスイメージは起動しない。

    凍結時の ``sys.executable`` は EXE 本体なので探さない。
    非凍結時も同じインタプリタは ``find_spec`` 済みで、再起動しない。
    """
    try:
        return Path(candidate).resolve() == Path(sys.executable).resolve()
    except OSError:
        return candidate == sys.executable


def _probe_theta_python(candidate: str) -> bool:
    """``candidate`` が theta と pyarrow を持つか。shell は使わない。"""
    try:
        completed = subprocess.run(
            [candidate, "-c", _THETA_PROBE_CODE],
            timeout=5,
            shell=False,
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _log.warning("Theta python probe failed for %s: %s", candidate, exc)
        return False
    return completed.returncode == 0


def _safe_search_dirs() -> list[Path]:
    """Absolute ``PATH`` entries, minus empty / ``.`` / relative entries and the CWD.

    A model folder opened from Explorer can become the CWD. A ``python.exe``
    planted next to the weights must never be started.
    """
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        cwd = None
    dirs: list[Path] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        text = entry.strip().strip('"')
        if not text or text == os.curdir:
            continue
        candidate = Path(text)
        if not candidate.is_absolute():
            continue
        try:
            if cwd is not None and candidate.resolve() == cwd:
                continue
        except OSError:
            continue
        dirs.append(candidate)
    return dirs


def _which_without_cwd(name: str) -> str | None:
    """``shutil.which`` without the current directory (Windows: ``.exe`` only)."""
    dirs = _safe_search_dirs()
    if os.name == "nt":
        # shutil.which は path= を渡しても Windows ではカレントを先頭に足し、.bat / .cmd も拾う。
        for directory in dirs:
            exe = directory / f"{name}.exe"
            if exe.is_file():
                return str(exe)
        return None
    return shutil.which(name, path=os.pathsep.join(str(d) for d in dirs))


def _env_python_override() -> str | None:
    env_py = os.environ.get("LLM_DNA_THETA_PYTHON", "").strip().strip('"')
    if not env_py:
        return None
    candidate = Path(env_py)
    if not candidate.is_absolute() or not candidate.is_file():
        _log.warning("LLM_DNA_THETA_PYTHON ignored (must be an absolute path to a file): %s", env_py)
        return None
    if os.name == "nt" and candidate.suffix.lower() != ".exe":
        _log.warning("LLM_DNA_THETA_PYTHON ignored (Windows requires a .exe): %s", env_py)
        return None
    return str(candidate)


def _external_python_candidates() -> list[str]:
    raw: list[str] = []
    env_py = _env_python_override()
    if env_py:
        raw.append(env_py)
    for name in ("python", "python3"):
        found = _which_without_cwd(name)
        if found:
            raw.append(found)
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in raw:
        if _is_current_executable(candidate):
            continue
        try:
            key = str(Path(candidate).resolve())
        except OSError:
            key = candidate
        if key in seen:
            continue
        seen.add(key)
        ordered.append(candidate)
    return ordered


def _find_external_theta_python() -> str | None:
    """プロセス内に theta が無いときだけ、別インタプリタを 1 回探す。

    ``sys.frozen`` のときは ``sys.executable``（EXE 本体）を候補にしない。
    """
    global _EXTERNAL_PY_CHECKED, _EXTERNAL_PY_PATH
    with _EXTERNAL_PY_LOCK:
        if _wsl_theta_installed():
            return None
        if _EXTERNAL_PY_CHECKED:
            return _EXTERNAL_PY_PATH
        found: str | None = None
        for candidate in _external_python_candidates():
            if _probe_theta_python(candidate):
                found = candidate
                break
        _EXTERNAL_PY_CHECKED = True
        _EXTERNAL_PY_PATH = found
        return found


def _runtime_mode(has_inproc: bool, ext_py: str | None) -> str:
    if has_inproc:
        return "in_process"
    if ext_py:
        return "external_python"
    return "none"


def _read_model_meta(model_dir: Path) -> str | None:
    for cfg in (model_dir / "model" / "config.json", model_dir / "config.json"):
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    ver = data.get("version") or data.get("model_version")
                    if ver:
                        return str(ver)
            except (OSError, json.JSONDecodeError):
                pass
    return None


def _inspect_root(root: Path) -> dict[str, Any] | None:
    if not root.is_dir():
        return None
    for variant in _variant_search_order():
        mdir = root / variant
        hit = inspect_variant_dir(mdir, variant)
        if hit is not None:
            return {
                "root": root,
                "variant": variant,
                "model_version": hit["model_version"],
                "model_dir_exists": True,
                "model_safetensors": hit["model_safetensors"],
                "lape_safetensors": hit["lape_safetensors"],
                "population_parquet": hit["population_parquet"],
            }
    return None


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env_dir = os.environ.get("LLM_DNA_THETA_CACHE", "").strip()
    if env_dir:
        roots.append(Path(env_dir))
    roots.append(models_dir())
    roots.append(Path.home() / ".cache" / "wsl-theta")
    return roots


def diagnose_theta_gate() -> dict[str, object]:
    roots = _candidate_roots()
    primary_root = roots[0]
    found: dict[str, Any] | None = None
    for r in roots:
        hit = _inspect_root(r)
        if hit is not None:
            found = hit
            break

    has_inproc = _wsl_theta_installed()
    ext_py = None if has_inproc else _find_external_theta_python()
    has_pkg = has_inproc or (ext_py is not None)
    has_cuda = _cuda_available()
    runtime_mode = _runtime_mode(has_inproc, ext_py)

    if found is None:
        checks = {
            "models_dir": str(primary_root),
            "detected_model": "none",
            "model_safetensors": False,
            "lape_safetensors": (primary_root / "lape.safetensors").is_file(),
            "population_parquet": (primary_root / "population.parquet").is_file(),
            "wsl_theta_pkg": has_pkg,
            "runtime_mode": runtime_mode,
            "cuda": has_cuda,
            "pyarrow": importlib.util.find_spec("pyarrow") is not None,
        }
        return {
            "available": False,
            "runtime_state": "missing",
            "model_version": None,
            "display_label": "Theta 未配置 (Tier 1 静的のみ)",
            "models_dir": str(primary_root),
            "checks": checks,
            "reason": f"分析用モデル Theta が {primary_root} に未配置です（設定からダウンロード可能 / Tier 1 静的検査で動作中）",
        }

    files_ready = bool(found["model_safetensors"] and found["lape_safetensors"] and found["population_parquet"])
    version_label = str(found["model_version"])
    checks = {
        "models_dir": str(found["root"]),
        "detected_model": version_label,
        "model_safetensors": bool(found["model_safetensors"]),
        "lape_safetensors": bool(found["lape_safetensors"]),
        "population_parquet": bool(found["population_parquet"]),
        "wsl_theta_pkg": has_pkg,
        "runtime_mode": runtime_mode,
        "cuda": has_cuda,
        "pyarrow": importlib.util.find_spec("pyarrow") is not None,
    }

    if files_ready and has_pkg:
        return {
            "available": True,
            "runtime_state": "running",
            "model_version": version_label,
            "display_label": f"Theta ({version_label}) 起動中",
            "models_dir": str(found["root"]),
            "checks": checks,
            "reason": None,
        }

    if files_ready and not has_pkg:
        return {
            "available": False,
            "runtime_state": "staged_no_runtime",
            "model_version": version_label,
            "display_label": f"Theta ({version_label}) 配置済・ランタイム未接続",
            "models_dir": str(found["root"]),
            "checks": checks,
            "reason": f"{version_label} は配置済みですが wsl-theta ランタイムが未導入です（Tier 1 静的検査のみ）",
        }

    missing_parts = [
        name
        for name, ok in (
            ("model.safetensors", found["model_safetensors"]),
            ("lape.safetensors", found["lape_safetensors"]),
            ("population.parquet", found["population_parquet"]),
        )
        if not ok
    ]
    return {
        "available": False,
        "runtime_state": "incomplete",
        "model_version": version_label,
        "display_label": f"Theta ({version_label}) ファイル不足",
        "models_dir": str(found["root"]),
        "checks": checks,
        "reason": f"{version_label} の必須ファイルが不足しています: {', '.join(missing_parts)}",
    }


def _locate_ready_variant() -> tuple[Path, str] | None:
    """重みが揃ったバリアントディレクトリと表示名。無ければ None。"""
    for root in _candidate_roots():
        if not root.is_dir():
            continue
        for variant in _variant_search_order():
            hit = inspect_variant_dir(root / variant, variant)
            if hit is not None and hit["files_ready"]:
                return root / variant, str(hit["model_version"])
    return None


def _theta_worker_script() -> Path:
    """凍結時は展開先、通常時はリポジトリ内の worker.py。"""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass) / "model_genome" / "theta" / "worker.py"
    return Path(__file__).resolve().parents[1] / "theta" / "worker.py"


def _unavailable(reason: str) -> ThetaPanel:
    text = reason if len(reason) <= _REASON_LIMIT else reason[:_REASON_LIMIT]
    return ThetaPanel(status="unavailable", reason=text, neighbors=[])


def _stop_theta_process(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                _log.warning("Theta subprocess did not exit within 2s after kill")
    except OSError as exc:
        _log.warning("Theta subprocess stop failed: %s", exc)


def _read_stdout(proc: subprocess.Popen[str], sink: queue.Queue[str | None]) -> None:
    try:
        stdout = proc.stdout
        if stdout is None:
            return
        for line in stdout:
            sink.put(line)
    except (OSError, ValueError) as exc:
        _log.warning("Theta stdout read failed: %s", exc)
    finally:
        sink.put(None)


def _read_stderr(proc: subprocess.Popen[str], chunks: list[str]) -> None:
    """Drain stderr to EOF, keeping only the last ``_STDERR_TAIL_CHARS``.

    Reading a fixed 64KiB once left the pipe full on a chatty worker, which
    then blocked on its next stderr write and never finished.
    """
    tail = ""
    try:
        stderr = proc.stderr
        if stderr is None:
            return
        while True:
            block = stderr.read(_STDERR_READ_CHARS)
            if not block:
                break
            tail = (tail + block)[-_STDERR_TAIL_CHARS:]
    except (OSError, ValueError) as exc:
        _log.warning("Theta stderr read failed: %s", exc)
    finally:
        if tail:
            chunks.append(tail)


def _panel_from_worker(payload: object) -> ThetaPanel:
    if not isinstance(payload, dict):
        raise TypeError("Theta result is missing status")
    data = dict(payload)
    sampling = data.pop("sampling", None)
    panel = ThetaPanel(**data)
    if isinstance(sampling, dict) and sampling:
        return panel.model_copy(update={"sampling": sampling})
    return panel


def _run_inprocess_theta(
    path: Path,
    variant_dir: Path,
    version_label: str,
    on_progress: Callable[[float, int, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> ThetaPanel:
    """プロセス内の worker。``InterruptedError`` はそのまま外へ出す。"""
    try:
        panel = encode_and_match(
            path,
            variant_dir,
            version_label,
            on_progress=on_progress,
            cancel_check=cancel_check,
        )
        return _panel_from_worker(panel)
    except InterruptedError:
        raise
    # 同一プロセスで torch を動かすため、どの失敗も Theta 欄だけの unavailable に閉じ込める。
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "Theta in-process failed (%s) for %s: %s", type(exc).__name__, path.name, exc, exc_info=True
        )
        return _unavailable(f"Theta 実行エラー: {exc}")


def _run_external_theta(
    python_exe: str,
    path: Path,
    variant_dir: Path,
    version_label: str,
    on_progress: Callable[[float, int, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> ThetaPanel:
    """別インタプリタの worker.py。キャンセル時はプロセスを止めて InterruptedError。"""
    script = _theta_worker_script()
    if not script.is_file():
        return _unavailable("Theta 実行エラー: worker.py が見つかりません")
    if cancel_check is not None and cancel_check():
        raise InterruptedError("cancelled")
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["PYTHONUTF8"] = "1"
    payload = json.dumps(
        {
            "target_path": str(path.resolve()),
            "variant_dir": str(variant_dir.resolve()),
            "version_label": version_label,
        },
        ensure_ascii=False,
    )
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [python_exe, str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            env=env,
            **_no_window_kwargs(),
        )
        lines: queue.Queue[str | None] = queue.Queue()
        err_chunks: list[str] = []
        threading.Thread(target=_read_stdout, args=(proc, lines), daemon=True).start()
        err_reader = threading.Thread(target=_read_stderr, args=(proc, err_chunks), daemon=True)
        err_reader.start()
        try:
            assert proc.stdin is not None
            proc.stdin.write(payload)
            proc.stdin.close()
        except (OSError, AssertionError) as exc:
            _stop_theta_process(proc)
            return _unavailable(f"Theta 実行エラー: {exc}")
        panel: dict[str, Any] | None = None
        deadline = time.monotonic() + _THETA_WORKER_TIMEOUT_S
        while True:
            if cancel_check is not None and cancel_check():
                _stop_theta_process(proc)
                raise InterruptedError("cancelled")
            if time.monotonic() > deadline:
                _stop_theta_process(proc)
                _log.warning("Theta worker exceeded %ss for %s; stopped", _THETA_WORKER_TIMEOUT_S, path.name)
                return _unavailable(f"Theta 実行エラー: worker が {_THETA_WORKER_TIMEOUT_S} 秒以内に終了しません")
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                break
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                _log.warning("Theta worker emitted non-JSON: %s", text[:200])
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("event")
            if kind == "progress" and on_progress is not None:
                try:
                    on_progress(
                        float(event.get("pct") or 0.0),
                        int(event.get("bytes") or 0),
                        str(event.get("label") or ""),
                    )
                except InterruptedError:
                    _stop_theta_process(proc)
                    raise
                except (TypeError, ValueError) as exc:
                    _log.warning("Theta progress event skipped: %s", exc)
                    continue
            elif kind == "result" and isinstance(event.get("panel"), dict):
                panel = event["panel"]
        if cancel_check is not None and cancel_check():
            _stop_theta_process(proc)
            raise InterruptedError("cancelled")
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _stop_theta_process(proc)
            return _unavailable("Theta 実行エラー: worker が終了しません")
        if panel is None:
            # プロセス終了後も stderr スレッドが末尾を書き終えるまで少し待つ。
            err_reader.join(timeout=_STDERR_JOIN_TIMEOUT_S)
            err = err_chunks[0].strip() if err_chunks else ""
            # トレースバックは最後の行が原因。末尾側を残す。
            detail = err[-300:] if err else f"exit {proc.returncode}"
            return _unavailable(f"Theta 実行エラー: {detail}")
        return _panel_from_worker(panel)
    except InterruptedError:
        if proc is not None:
            _stop_theta_process(proc)
        raise
    except (OSError, ValueError, TypeError) as exc:
        if proc is not None:
            _stop_theta_process(proc)
        _log.warning("Theta external runtime failed for %s: %s", path.name, exc)
        return _unavailable(f"Theta 実行エラー: {exc}")
    finally:
        if proc is not None and proc.poll() is None:
            _stop_theta_process(proc)


def run_theta_panel(
    path: Path,
    fmt: str,
    *,
    deep_verify: bool = False,
    on_progress: Callable[[float, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> ThetaPanel:
    """Theta 近傍パネル。Stage 1 は重みを載せず、Stage 2 だけ 128D 照合する。

    Args:
        path: 検査対象。モデルの forward は走らせない。
        fmt: 検出済みフォーマット名。
        deep_verify: True のとき safetensors をオフラインで符号化する。
        on_progress: Stage 2 の ``(pct, bytes, label)``。
        cancel_check: True なら Stage 2 を ``InterruptedError("cancelled")`` で止める。

    Returns:
        状態付きパネル。実行失敗は ``unavailable``。キャンセルだけ例外で出す。

    Raises:
        InterruptedError: Stage 2 の照合中にキャンセルされた。
    """
    gate = diagnose_theta_gate()
    if not gate["available"]:
        return ThetaPanel(status="unavailable", reason=str(gate.get("reason")), neighbors=[])
    if fmt != "safetensors":
        return ThetaPanel(
            status="skipped",
            reason=f"Theta ({gate.get('model_version')}) は safetensors/LoRA 対象（GGUF は Tier 1 静的検査を使用）",
            neighbors=[],
        )
    if not deep_verify:
        # Stage 1 の同期解析では 5.5GB の Theta 重みを載しない。
        return ThetaPanel(
            status="ready",
            reason=f"Theta ({gate.get('model_version')}) 起動中・待機（Stage 2 厳密検証で 128D 重み空間近傍照合を実行）",
            neighbors=[],
        )
    if cancel_check is not None and cancel_check():
        raise InterruptedError("cancelled")
    located = _locate_ready_variant()
    if located is None:
        return ThetaPanel(status="unavailable", reason="Theta 実行エラー: バリアントディレクトリを解決できません", neighbors=[])
    variant_dir, version_label = located
    if _wsl_theta_installed():
        return _run_inprocess_theta(path, variant_dir, version_label, on_progress, cancel_check)
    ext_py = _find_external_theta_python()
    if ext_py:
        return _run_external_theta(ext_py, path, variant_dir, version_label, on_progress, cancel_check)
    return _unavailable("Theta 実行エラー: ランタイムを起動できません")
