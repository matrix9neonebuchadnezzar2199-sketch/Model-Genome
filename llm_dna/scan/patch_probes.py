from __future__ import annotations

import json
import mmap
import re
from pathlib import Path

from llm_dna.parsers.gguf_reader import GGUFFile, TensorInfo
from llm_dna.paths import references_dir
from llm_dna.scan.dequant import bytes_for_row_prefix, dequant_row, projection_ratio, row_l2_norm
from llm_dna.schema.report import PatchFindings

RESIDUAL_HINTS = re.compile(r"(attn_output|ssm_out|ffn_down|resid)", re.I)
HEAD_HINTS = re.compile(r"(output\.weight|token_embd|lm_head)", re.I)
_DIRECTION_1D = re.compile(r"^direction\.\d+$", re.I)


def _load_refusal_vector() -> list[float] | None:
    cfg = references_dir() / "refusal_direction.json"
    if not cfg.is_file():
        return None
    try:
        payload = json.loads(cfg.read_text(encoding="utf-8"))
        vec = payload.get("direction")
        if isinstance(vec, list) and len(vec) > 8:
            return [float(x) for x in vec]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return None


def _is_controlvector(gf: GGUFFile | None) -> bool:
    if gf is None:
        return False
    arch = str(gf.metadata.get("general.architecture") or "").lower()
    return arch == "controlvector"


def _controlvector_directions(gf: GGUFFile, mm: mmap.mmap) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in gf.tensors:
        if not _DIRECTION_1D.match(t.name) or t.type_name != "F32" or len(t.shape) != 1:
            continue
        n = t.shape[0]
        raw = gf.read_tensor_prefix(mm, t, n * 4)
        row = dequant_row("F32", raw or b"", n) if raw else None
        if row:
            vecs.append(row)
    return vecs


def _sample_matrix_row(gf: GGUFFile, mm: mmap.mmap, t: TensorInfo) -> list[float] | None:
    if len(t.shape) != 2:
        return None
    hidden_out, hidden_in = int(t.shape[0]), int(t.shape[1])
    if hidden_out > 0 and hidden_in > 0:
        # Residual weights are [out, in]; sample output row 0 along input dim
        n_elems = hidden_in
        per = bytes_for_row_prefix(t.type_name, n_elems)
        if per is None:
            return None
        raw = gf.read_tensor_prefix(mm, t, per)
        return dequant_row(t.type_name, raw or b"", n_elems) if raw else None
    return None


def _probe_tensor(
    gf: GGUFFile, mm: mmap.mmap, t: TensorInfo, direction: list[float] | None
) -> dict:
    if RESIDUAL_HINTS.search(t.name) and direction:
        row = _sample_matrix_row(gf, mm, t)
        if row is None and len(t.shape) == 1 and t.type_name == "F32":
            raw = gf.read_tensor_prefix(mm, t, t.shape[0] * 4)
            row = dequant_row("F32", raw or b"", t.shape[0]) if raw else None
        if row and len(row) == len(direction):
            ratio = projection_ratio(row, direction)
            return {"projection_ratio": ratio, "norm": row_l2_norm(row)}
    if HEAD_HINTS.search(t.name) and t.type_name == "Q8_0" and len(t.shape) == 2:
        _rows, cols = t.shape
        per = bytes_for_row_prefix("Q8_0", min(32, cols))
        if per:
            row_bytes = gf.read_tensor_prefix(mm, t, per) or b""
            row = dequant_row("Q8_0", row_bytes, min(32, cols))
            if row and row_l2_norm(row) < 1e-6:
                return {"lm_head_row_suppressed": True}
    return {}


def scan_patches(path: Path, mm: mmap.mmap, gf: GGUFFile | None) -> tuple[PatchFindings, list[float], list[str]]:
    finding, sparkline, _layer_scores, notes = scan_patches_by_layer(path, mm, gf)
    return finding, sparkline, notes


def scan_patches_by_layer(
    path: Path, mm: mmap.mmap, gf: GGUFFile | None
) -> tuple[PatchFindings, list[float], dict[int, float], list[str]]:
    notes: list[str] = []
    sparkline: list[float] = []
    if gf is None:
        return PatchFindings.none_observed, sparkline, {}, notes

    if _is_controlvector(gf):
        dirs = _controlvector_directions(gf, mm)
        notes.append(f"controlvector: {len(dirs)} refusal-direction tensors detected")
        return PatchFindings.none_observed, sparkline, {}, notes

    direction = _load_refusal_vector()
    if direction is None:
        notes.append("Gate C3: no local refusal direction dictionary")
    ablit_score = 0.0
    ja_hint = False
    layer_scores: dict[int, float] = {}
    probed = 0
    for t in gf.tensors:
        if not RESIDUAL_HINTS.search(t.name):
            if "output.weight" in t.name or t.name.endswith("output.weight"):
                info = _probe_tensor(gf, mm, t, None)
                if info.get("lm_head_row_suppressed"):
                    ja_hint = True
            continue
        info = _probe_tensor(gf, mm, t, direction)
        pr = info.get("projection_ratio")
        if isinstance(pr, float):
            probed += 1
            layer_m = re.search(r"blk\.(\d+)", t.name)
            layer_i = int(layer_m.group(1)) if layer_m else 0
            layer_scores[layer_i] = max(layer_scores.get(layer_i, 0.0), pr)
            if pr < 0.02:
                ablit_score += 1.0
    if probed == 0 and direction and any(RESIDUAL_HINTS.search(t.name) for t in gf.tensors):
        notes.append("residual tensors present but refusal projection not measurable on sampled rows")
    for layer in sorted(layer_scores.keys())[:48]:
        sparkline.append(layer_scores[layer])
    finding = PatchFindings.none_observed
    if ablit_score >= 3.0:
        finding = PatchFindings.abliteration_signature
        notes.append(f"low refusal projection layers counted: {int(ablit_score)}")
    elif ja_hint:
        finding = PatchFindings.ja_vocab_patch
    return finding, sparkline, layer_scores, notes