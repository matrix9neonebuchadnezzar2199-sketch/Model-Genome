from __future__ import annotations

import json
import struct
from dataclasses import dataclass

# ヘッダ JSON だけを見る。テンソル実体はロードしない（非実行）。
_MAX_EXTRACTED_TENSORS = 2000
_MAX_NAME_PREVIEW = 256
_MAX_CUSTOM_NAMES = 32
_MAX_METADATA_KEYS = 32
# これらに部分一致しない名前だけを「標準外」として残す。
_STANDARD_NAME_PARTS = (
    "embed_tokens",
    "lm_head",
    "model.layers.",
    "norm",
    "blk.",
    "output",
)
# 投機デコード draft（dflash2 等）の通常部品。通常 LLM には適用しない。
_DRAFT_STANDARD_PARTS = (
    "fc.",
    "hidden_norm.",
    "norm.",
    "candidate_selector.",
    "layers.",
)


@dataclass
class SafetensorsScanResult:
    ok: bool
    issues: list[str]
    metadata: dict


def _is_standard_tensor_name(name: str, *, draft_module: bool = False) -> bool:
    """通常 LLM 名、または draft モジュール時の標準 draft 名なら真。"""
    if any(part in name for part in _STANDARD_NAME_PARTS):
        return True
    if draft_module and any(part in name for part in _DRAFT_STANDARD_PARTS):
        return True
    return False


def _is_draft_speculative_module(header_metadata: dict[str, str], header: dict) -> bool:
    """Strata dflash2 のような投機デコード draft か。

    メタデータ偽装だけで成立しないよう、テンソル名構造（candidate_selector.、または
    layers.0. と attention_conv. / mlp_conv. / self_attn. の同居）を必須とする。
    """
    has_layers0 = False
    has_marker = False
    has_self_attn = False
    for name in header:
        if name == "__metadata__":
            continue
        text = str(name)
        if "layers.0." in text:
            has_layers0 = True
        if "candidate_selector." in text or "attention_conv." in text or "mlp_conv." in text:
            has_marker = True
        if "layers.0.self_attn." in text:
            has_self_attn = True
        if has_layers0 and has_marker:
            return True
    has_dflash_tag = "dflash" in str(header_metadata.get("format", "")).lower()
    return has_dflash_tag and (has_marker or (has_layers0 and has_self_attn))


def _dtype_label(spec: dict) -> str:
    raw = spec.get("dtype")
    if isinstance(raw, str) and raw:
        return raw
    return "unknown"


def _string_metadata(header: dict) -> dict[str, str]:
    """Keep string values only. Non-strings can hide nested objects we will not walk."""
    raw = header.get("__metadata__")
    if not isinstance(raw, dict):
        return {}
    kept: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            continue
        kept[str(key)] = value
        if len(kept) >= _MAX_METADATA_KEYS:
            break
    return kept


def _collect_tensor_meta(header: dict, issues: list[str]) -> tuple[list[tuple[str, int, int]], dict]:
    """Validate offset specs and cap the name/dtype extract so a huge header stays bounded."""
    header_metadata = _string_metadata(header)
    draft_module = _is_draft_speculative_module(header_metadata, header)
    ranges: list[tuple[str, int, int]] = []
    preview: list[tuple[str, str]] = []
    dtype_hist: dict[str, int] = {}
    custom: list[str] = []
    extracted = 0
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec, dict):
            issues.append(f"bad tensor spec {name}")
            continue
        offs = spec.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2:
            issues.append(f"bad offsets {name}")
            continue
        try:
            start, stop = int(offs[0]), int(offs[1])
        except (TypeError, ValueError, OverflowError):
            issues.append(f"bad offsets {name}")
            continue
        if start < 0 or stop < start:
            issues.append(f"invalid range {name}")
        ranges.append((name, start, stop))
        if extracted >= _MAX_EXTRACTED_TENSORS:
            continue
        extracted += 1
        dtype = _dtype_label(spec)
        dtype_hist[dtype] = dtype_hist.get(dtype, 0) + 1
        if len(preview) < _MAX_NAME_PREVIEW:
            preview.append((name, dtype))
        if len(custom) < _MAX_CUSTOM_NAMES and not _is_standard_tensor_name(str(name), draft_module=draft_module):
            custom.append(str(name))
    metadata = {
        "tensor_count": len(ranges),
        "tensor_names": [name for name, _dtype in preview],
        "dtype_hist": dtype_hist,
        "custom_tensors": custom,
        "header_metadata": header_metadata,
        # pipeline が tensors_sample へ dtype を写すための並び。名前プレビューと同じ上限。
        "tensor_preview": [{"name": name, "dtype": dtype} for name, dtype in preview],
    }
    if draft_module:
        metadata["model_role"] = "draft_speculative_module"
    return ranges, metadata


def scan_safetensors_header(data: bytes, file_size: int, *, max_header: int = 16 * 1024 * 1024) -> SafetensorsScanResult:
    """Parse a safetensors JSON header without loading tensor payloads.

    Args:
        data: Header window only (length prefix plus JSON). Callers must cap this slice.
        file_size: Real file size, used to reject offsets past EOF.
        max_header: Maximum accepted JSON header length in bytes.

    Returns:
        Scan result. ``metadata`` always includes ``tensor_count`` plus name,
        dtype, custom-tensor, and string ``__metadata__`` extracts when the
        header parses. Draft modules (dflash) also set ``model_role``.
        Payload bytes are never interpreted.

    Raises:
        None. Malformed headers come back as ``ok=False``.
    """
    issues: list[str] = []
    if len(data) < 8:
        return SafetensorsScanResult(False, ["truncated header length"], {})
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len > max_header:
        issues.append(f"header length {header_len} exceeds cap {max_header}")
    end = 8 + header_len
    if end > len(data) or end > file_size:
        issues.append("header extends past file")
        return SafetensorsScanResult(False, issues, {})
    try:
        header = json.loads(data[8:end].decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        return SafetensorsScanResult(False, [f"invalid json header: {exc}"], {})
    if not isinstance(header, dict):
        return SafetensorsScanResult(False, ["header not object"], {})
    ranges, metadata = _collect_tensor_meta(header, issues)
    ranges.sort(key=lambda item: item[1])
    payload_base = end
    for i, (name, start, stop) in enumerate(ranges):
        abs_stop = payload_base + stop
        if abs_stop > file_size:
            issues.append(f"tensor {name} past EOF")
        if i and start < ranges[i - 1][2]:
            issues.append(f"overlapping offsets near {name}")
    return SafetensorsScanResult(len(issues) == 0, issues, metadata)
