"""Theta 128D 近傍照合。対象重みは実行せず、オフラインの分析モデルだけを載せる。

このファイルは ``model_genome`` を import しない。プロセス内
（``from model_genome.theta.worker import encode_and_match``）と、凍結 EXE から
起動した別インタプリタ（``python worker.py``）の両方で動く。
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

_MAX_THETA_TENSORS = 64
_MAX_THETA_BYTES = 64 * 1024 * 1024
_LATENT_DIM = 128
_CPU_MAX_WINDOWS = 8
_CUDA_MAX_WINDOWS = 32
_ENCODE_BATCH_SIZE = 2
_REASON_LIMIT = 500
_MISSING_NAME_CAP = 64
# safetensors の浮動小数 dtype だけを載せる。整数・bool は符号化しない。
_FLOAT_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
}
_OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")

# 5GB 級の重みを並行 encode しない。キャッシュは同時に 1 件だけ。
_PIPE_LOCK = threading.Lock()
_PIPE_CACHE: dict[tuple[str, str], tuple[Any, Any, int]] = {}


def _emit(on_progress: Callable[[float, int, str], None] | None, pct: float, nbytes: int, label: str) -> None:
    if on_progress is None:
        return
    on_progress(float(pct), int(nbytes), label)


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise InterruptedError("cancelled")


def _fail_reason(exc: BaseException) -> str:
    reason = f"Theta 実行エラー: {exc}"
    if len(reason) > _REASON_LIMIT:
        return reason[:_REASON_LIMIT]
    return reason


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    # ドライバ不整合では RuntimeError 以外も出る。CPU へ落とすだけで解析は続ける。
    except Exception as exc:  # noqa: BLE001
        _log.warning("Theta CUDA probe failed: %s", exc)
        return False


def _push_offline() -> dict[str, str | None]:
    saved = {key: os.environ.get(key) for key in _OFFLINE_ENV}
    for key in _OFFLINE_ENV:
        os.environ[key] = "1"
    return saved


def _pop_offline(saved: dict[str, str | None]) -> None:
    for key, old in saved.items():
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def _read_json_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"JSON object expected: {path.name}")
    return data


def _import_theta_builders() -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Hub へ行かない構築子だけを取る。``from_pretrained`` は使わない。"""
    from theta.configuration import ThetaConfig
    from theta.lape import LAPEStore
    from theta.modeling import ThetaModel

    try:
        from theta.pipeline_weight_space import PIPELINE_CONFIG, WeightSpacePipeline
    except ImportError:
        from theta.pipeline import PIPELINE_CONFIG, WeightSpacePipeline
    return ThetaConfig, ThetaModel, LAPEStore, WeightSpacePipeline, PIPELINE_CONFIG


def _load_pipeline_direct(variant_dir: Path) -> tuple[Any, Any, int]:
    """チェックポイントをローカルファイルだけで組み立てる。

    transformers v5 では ``ThetaConfig.__init__(d_model, num_layers)`` が
    必須引数を持つため ``WeightSpacePipeline.from_pretrained`` が壊れる。
    meta デバイス上に器を作り、``assign=True`` で CPU 重みを載せる。

    Returns:
        ``(pipeline, lape_store or None, lape_dim)``。

    Raises:
        OSError: 設定または重みを読めない。
        ValueError: 設定 JSON が Theta の形ではない。
        TypeError: 設定 JSON がオブジェクトではない。
        ImportError: ``theta`` ランタイムが無い。
    """
    import torch
    from safetensors.torch import load_file

    saved = _push_offline()
    try:
        config_path = variant_dir / "model" / "config.json"
        if not config_path.is_file():
            config_path = variant_dir / "config.json"
        raw = _read_json_object(config_path)
        theta_config, theta_model, lape_store_cls, pipeline_cls, pipeline_config = _import_theta_builders()
        cfg = theta_config(d_model=int(raw["d_model"]), num_layers=int(raw["num_layers"]))
        with torch.device("meta"):
            model = theta_model(cfg)
        weights_path = variant_dir / "model" / "model.safetensors"
        if not weights_path.is_file():
            weights_path = variant_dir / "model.safetensors"
        state_dict = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state_dict, strict=True, assign=True)
        model.eval()

        lape_path = variant_dir / "preprocessing" / "lape_config.json"
        lape_cfg: dict[str, Any] = {}
        if lape_path.is_file():
            loaded = _read_json_object(lape_path)
            lape_cfg = loaded
        lape_dim = int(lape_cfg.get("dim", 512))
        if lape_dim <= 0:
            raise ValueError(f"invalid LAPE dim {lape_dim}")

        pre = variant_dir / "preprocessing"
        store = None
        if (pre / "lape_index.json").is_file() and (pre / "lape.safetensors").is_file():
            store = lape_store_cls(pre)
        pipe = pipeline_cls(model=model, lape_config=lape_cfg, lape_store=store, **pipeline_config)
        return pipe, store, lape_dim
    finally:
        _pop_offline(saved)


def _pipeline_cached(variant_dir: Path) -> tuple[Any, Any, int]:
    """Caller holds ``_PIPE_LOCK``. 重みは CPU のまま（GPU OOM で共有器を壊さない）。"""
    device = "cuda" if _cuda_available() else "cpu"
    key = (str(variant_dir.resolve()), device)
    cached = _PIPE_CACHE.get(key)
    if cached is not None:
        return cached
    _PIPE_CACHE.clear()
    loaded = _load_pipeline_direct(variant_dir)
    _PIPE_CACHE[key] = loaded
    return loaded


def _float_nbytes(dtype: str, shape: object) -> int | None:
    width = _FLOAT_BYTES.get(dtype.upper())
    if width is None or not isinstance(shape, (list, tuple)):
        return None
    numel = 1
    for dim in shape:
        if isinstance(dim, bool):
            return None
        try:
            dim_i = int(dim)
        except (TypeError, ValueError):
            return None
        if dim_i < 0 or (dim_i != 0 and numel > (_MAX_THETA_BYTES // width)):
            return None
        numel *= dim_i
    nbytes = numel * width
    if nbytes <= 0 or nbytes > _MAX_THETA_BYTES:
        return None
    return nbytes


def _theta_sampling_dict(
    *,
    sampled_tensors: int,
    sampled_bytes: int,
    total_tensors: int,
    missing: list[str],
) -> dict[str, Any]:
    """実測サンプル量。上限は触っていない本数ではなく cap 定数そのもの。"""
    return {
        "sampled_tensors": sampled_tensors,
        "sampled_bytes": sampled_bytes,
        "total_tensors": total_tensors,
        "max_tensors": _MAX_THETA_TENSORS,
        "max_bytes": _MAX_THETA_BYTES,
        "limits": {"max_tensors": _MAX_THETA_TENSORS, "max_bytes": _MAX_THETA_BYTES},
        "missing": missing[:_MISSING_NAME_CAP],
    }


def _load_capped_state(
    path: Path,
    on_progress: Callable[[float, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """対象 safetensors を実行せず、浮動小数を 64 本 / 64MiB まで CPU にコピーする。

    Args:
        path: 検査対象の safetensors。forward は走らせない。
        on_progress: ``(pct, total_bytes, label)``。10% から 25% へ進める。
        cancel_check: True なら ``InterruptedError("cancelled")``。

    Returns:
        ``(state, total_bytes, sampling)``。``sampling`` は実測のみ（試行無しは呼び出し側で空辞書）。

    Raises:
        InterruptedError: 読み取り中にキャンセルされた。
    """
    from safetensors import safe_open

    state: dict[str, Any] = {}
    total = 0
    missing: list[str] = []
    _emit(on_progress, 10.0, 0, "theta read: open")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        names = list(handle.keys())
        total_tensors = len(names)
        span = max(len(names), 1)
        for index, name in enumerate(names):
            _check_cancel(cancel_check)
            if len(state) >= _MAX_THETA_TENSORS:
                missing.extend(str(n) for n in names[index:])
                break
            view = handle.get_slice(name)
            nbytes = _float_nbytes(str(view.get_dtype()), view.get_shape())
            kept = False
            if nbytes is not None and total + nbytes <= _MAX_THETA_BYTES:
                tensor = handle.get_tensor(name)
                actual = int(getattr(tensor, "nbytes", nbytes))
                if actual > 0 and total + actual <= _MAX_THETA_BYTES:
                    state[str(name)] = tensor
                    total += actual
                    kept = True
            if not kept:
                missing.append(str(name))
            if on_progress is not None and (kept or index == 0 or (index + 1) == len(names)):
                pct = 10.0 + 15.0 * ((index + 1) / span)
                on_progress(pct, total, f"theta read: {name}")
    _emit(on_progress, 25.0, total, "theta read: done")
    sampling = _theta_sampling_dict(
        sampled_tensors=len(state),
        sampled_bytes=total,
        total_tensors=total_tensors,
        missing=missing,
    )
    return state, total, sampling


def _build_lape_map(state: dict[str, Any], store: Any, lape_dim: int) -> tuple[dict[str, Any], int, int]:
    """既知の層はストアのベクトル、未知の名前は零ベクトル（オフライン草案を落とさない）。"""
    import torch
    from theta.lape import layer_string

    strings: dict[str, str] = {}
    for key, value in state.items():
        if not torch.is_tensor(value) or not value.is_floating_point() or value.numel() == 0:
            continue
        strings[str(key)] = layer_string(str(key), tuple(value.shape))
    found: dict[str, Any] = {}
    if store is not None and strings:
        found = store.lookup(sorted(set(strings.values())))
    lape_map: dict[str, Any] = {}
    hits = 0
    for key, text in strings.items():
        vector = found.get(text) if isinstance(found, dict) else None
        if vector is None:
            lape_map[key] = torch.zeros(lape_dim, dtype=torch.float32)
            continue
        lape_map[key] = vector
        hits += 1
    return lape_map, hits, len(strings)


def _sample_windows(windows: list[Any], cap: int) -> list[Any]:
    """``cap`` 以下ならそのまま。超えたら ``[0, n-1]`` を等間隔に取る（決定的）。"""
    count = len(windows)
    if cap <= 0 or count == 0:
        return []
    if count <= cap:
        return windows
    if cap == 1:
        return [windows[0]]
    last = count - 1
    step = cap - 1
    indices = [int(i * last / step) for i in range(cap)]
    return [windows[index] for index in indices]


def _as_numpy(obj: Any) -> Any:
    import numpy as np
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().float().cpu().numpy()
    return np.asarray(obj)


def _latent_rows(latents: Any) -> Any:
    import numpy as np

    if isinstance(latents, (list, tuple)):
        parts = []
        for item in latents:
            if isinstance(item, (list, tuple)):
                parts.append(_latent_rows(item))
                continue
            arr = np.asarray(_as_numpy(item), dtype=np.float64)
            if arr.size == 0 or arr.ndim == 0:
                raise ValueError("empty window latent")
            parts.append(arr.reshape(-1, arr.shape[-1]))
        if not parts:
            raise ValueError("empty latents")
        return np.concatenate(parts, axis=0)
    arr = np.asarray(_as_numpy(latents), dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim > 2:
        return arr.reshape(-1, arr.shape[-1])
    return arr


def _mean_l2(latents: Any) -> Any:
    """全窓の潜在を平均し、L2 正規化した 128 次元ベクトルを返す。"""
    import numpy as np

    rows = _latent_rows(latents)
    if rows.ndim != 2 or rows.shape[1] != _LATENT_DIM:
        raise ValueError(f"latent dim {getattr(rows, 'shape', None)} != (*, {_LATENT_DIM})")
    vec = rows.mean(axis=0)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("latent norm is zero")
    return vec / norm


def _json_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _similarity_pct(sim: float) -> float:
    pct = round(float(sim) * 100.0, 1)
    if pct < 0.0:
        return 0.0
    if pct > 100.0:
        return 100.0
    return pct


def _population_matrix(latent_col: Any, row_count: int) -> Any:
    import numpy as np

    try:
        flat = latent_col.values.to_numpy(zero_copy_only=False)
        return np.asarray(flat, dtype=np.float32).reshape(row_count, _LATENT_DIM)
    except (AttributeError, ValueError):
        return np.asarray(latent_col.to_pylist(), dtype=np.float32)


def _top_neighbors(parquet_path: Path, vec: Any) -> list[dict[str, Any]]:
    """``population.parquet`` の 128D からコサイン上位 5 件。ネットワークは使わない。"""
    import numpy as np
    import pyarrow.parquet as pq

    table = pq.read_table(
        parquet_path,
        columns=["model_idx", "latent", "domain", "task_group", "model_type"],
    )
    latent_col = table.column("latent").combine_chunks()
    matrix = _population_matrix(latent_col, len(latent_col))
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != _LATENT_DIM:
        raise ValueError(f"population latent shape {getattr(matrix, 'shape', None)} != (N, {_LATENT_DIM})")
    vec32 = np.asarray(vec, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    sims = np.full(matrix.shape[0], np.nan, dtype=np.float32)
    good = np.isfinite(norms) & (norms > 0.0)
    sims[good] = (matrix[good] @ vec32) / norms[good]
    model_idx = table.column("model_idx").to_pylist()
    domain = table.column("domain").to_pylist()
    task_group = table.column("task_group").to_pylist()
    model_type = table.column("model_type").to_pylist()
    neighbors: list[dict[str, Any]] = []
    for index in np.argsort(-sims)[: min(5, int(sims.shape[0]))]:
        i = int(index)
        sim = float(sims[i])
        if not np.isfinite(sim):
            continue
        model_type_s = _json_cell(model_type[i])
        domain_s = _json_cell(domain[i])
        task_s = _json_cell(task_group[i])
        idx_s = _json_cell(model_idx[i])
        neighbors.append(
            {
                "model_id": f"{model_type_s}/{domain_s}/{task_s}#{idx_s}",
                "domain": domain_s,
                "task_group": task_s,
                "model_type": model_type_s,
                "similarity_pct": _similarity_pct(sim),
            }
        )
    return neighbors


def _encode_selected(
    pipe: Any,
    selected: list[Any],
    bytes_loaded: int,
    on_progress: Callable[[float, int, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> list[Any]:
    import torch

    total = len(selected)
    if total == 0:
        raise ValueError("prepare_state returned no windows")
    encoded: list[Any] = []
    done = 0
    with torch.inference_mode():
        for start in range(0, total, _ENCODE_BATCH_SIZE):
            _check_cancel(cancel_check)
            batch = selected[start : start + _ENCODE_BATCH_SIZE]
            latents = pipe.model.encode(
                [window.tokens for window in batch],
                [window.pos for window in batch],
                signals=[window.signals for window in batch],
                batch_size=_ENCODE_BATCH_SIZE,
            )
            encoded.append(latents)
            done = min(start + len(batch), total)
            _check_cancel(cancel_check)
            _emit(
                on_progress,
                35.0 + 50.0 * (done / total),
                bytes_loaded,
                f"theta encode {done}/{total}",
            )
    return encoded


def encode_and_match(
    target_path: Path,
    variant_dir: Path,
    version_label: str,
    *,
    on_progress: Callable[[float, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """対象 safetensors を実行せず、Theta 128D の近傍 5 件を返す。

    Args:
        target_path: 検査対象。モデルの forward は走らせない。
        variant_dir: ローカルの Theta チェックポイント。
        version_label: 表示用のバリアント名。
        on_progress: ``(pct, bytes, label)``。
        cancel_check: True なら ``InterruptedError``。この例外は握り潰さない。

    Returns:
        ``status`` が ``ok`` または ``unavailable`` の辞書。

    Raises:
        InterruptedError: キャンセルされた。
    """
    sampling: dict[str, Any] = {}
    try:
        _check_cancel(cancel_check)
        state, bytes_loaded, sampling = _load_capped_state(
            target_path,
            on_progress=on_progress,
            cancel_check=cancel_check,
        )
        if not state:
            raise ValueError("no floating-point tensors within the 64MiB cap")
        _check_cancel(cancel_check)
        _emit(on_progress, 30.0, bytes_loaded, f"theta load: {version_label}")
        with _PIPE_LOCK:
            pipe, store, lape_dim = _pipeline_cached(variant_dir)
            _check_cancel(cancel_check)
            lape_map, lape_hits, lape_total = _build_lape_map(state, store, lape_dim)
            windows = list(pipe.prepare_state(state, lape=lape_map))
            _emit(on_progress, 35.0, bytes_loaded, f"theta prepare: {version_label}")
            if not windows:
                raise ValueError("prepare_state returned no windows")
            first_param = next(pipe.model.parameters(), None)
            on_cuda = first_param is not None and first_param.device.type == "cuda"
            cap = _CUDA_MAX_WINDOWS if on_cuda else _CPU_MAX_WINDOWS
            selected = _sample_windows(windows, cap)
            encoded = _encode_selected(pipe, selected, bytes_loaded, on_progress, cancel_check)
            # ロックを放す前に CPU 配列へコピーし、次の encode とバッファを共有しない。
            vec = _mean_l2(encoded)
        _check_cancel(cancel_check)
        _emit(on_progress, 88.0, bytes_loaded, "theta pool")
        _check_cancel(cancel_check)
        neighbors = _top_neighbors(variant_dir / "population.parquet", vec)
        _check_cancel(cancel_check)
        _emit(on_progress, 96.0, bytes_loaded, "theta match")
        return {
            "status": "ok",
            "reason": (
                f"Theta ({version_label}) 128D 近傍 {len(neighbors)} 件 "
                f"(LAPE 一致 {lape_hits}/{lape_total}, 窓 {len(selected)}/{len(windows)})"
            ),
            "neighbors": neighbors,
            "latent_dim": _LATENT_DIM,
            "sampling": sampling,
        }
    except InterruptedError:
        raise
    # torch / theta 内部の任意の失敗をパネルの unavailable に落とす。原因追跡のためトレースバックも残す。
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "Theta runtime failed (%s) for %s: %s",
            type(exc).__name__,
            target_path.name,
            exc,
            exc_info=True,
        )
        out: dict[str, Any] = {
            "status": "unavailable",
            "reason": _fail_reason(exc),
            "neighbors": [],
            "latent_dim": _LATENT_DIM,
        }
        if sampling:
            out["sampling"] = sampling
        return out


def _configure_utf8_stdio() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


def _write_event(payload: dict[str, Any]) -> None:
    out = sys.stdout
    if out is None:
        return
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


def _panel_from_stdin() -> dict[str, Any]:
    raw = sys.stdin.read()
    req = json.loads(raw)
    if not isinstance(req, dict):
        raise TypeError("JSON object expected")
    target = Path(str(req["target_path"]))
    variant = Path(str(req["variant_dir"]))
    label = str(req["version_label"])

    def on_progress(pct: float, nbytes: int, label_text: str) -> None:
        _write_event({"event": "progress", "pct": pct, "bytes": nbytes, "label": label_text})

    return encode_and_match(target, variant, label, on_progress=on_progress, cancel_check=None)


def _drop_shadowed_theta_path() -> None:
    """``model_genome`` ディレクトリが path にあると、導入済み theta より先に自パッケージを掴む。"""
    parent = Path(__file__).resolve().parent.parent
    kept: list[str] = []
    for entry in sys.path:
        try:
            if entry and Path(entry).resolve() == parent:
                continue
        except OSError:
            pass
        kept.append(entry)
    sys.path[:] = kept


def main() -> int:
    """stdin の JSON を読み、進捗と結果を stdout へ 1 行ずつ出す。"""
    _configure_utf8_stdio()
    _drop_shadowed_theta_path()
    try:
        panel = _panel_from_stdin()
    except InterruptedError:
        raise
    # 子プロセスの最上位。どんな失敗も result 行に変えないと、親は stdout の終端を待ったまま理由を失う。
    except Exception as exc:  # noqa: BLE001
        panel = {
            "status": "unavailable",
            "reason": _fail_reason(exc),
            "neighbors": [],
            "latent_dim": _LATENT_DIM,
        }
        _write_event({"event": "result", "panel": panel})
        return 1
    _write_event({"event": "result", "panel": panel})
    return 0 if panel.get("status") == "ok" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InterruptedError as exc:
        _configure_utf8_stdio()
        _write_event(
            {
                "event": "result",
                "panel": {
                    "status": "unavailable",
                    "reason": _fail_reason(exc),
                    "neighbors": [],
                    "latent_dim": _LATENT_DIM,
                },
            }
        )
        raise SystemExit(2) from exc
