from __future__ import annotations

import mmap
import re
import struct
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

from model_genome.guard.file_guard import GuardedHandle
from model_genome.guard.safetensors_scan import scan_safetensors_header
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.gguf_shard import (
    combined_shard_bytes,
    discover_shard_siblings,
    parse_shard_suffix,
)
from model_genome.parsers.shard_set import (
    MergedTensors,
    ShardSet,
    mapped_views,
    open_shard_set,
)
from model_genome.scan.dna_diff import scan_lineage
from model_genome.scan.expert_genre import map_experts
from model_genome.scan.patch_probes import (
    model_hidden_size,
    projection_floor,
    scan_patches_by_layer,
)
from model_genome.scan.security import detect_format, run_security_guard
from model_genome.scan.security_audit import build_security_inspection
from model_genome.scan.supply_chain import inspect_supply_chain
from model_genome.scan.theta_adapter import run_theta_panel
from model_genome.schema.report import (
    BlockNode,
    Capability,
    Coverage,
    DnaCandidate,
    DnaLineageResult,
    ExpertAnalysisSummary,
    FiveAxisReport,
    InspectionJobResult,
    InspectionScopeArea,
    JobStatus,
    LayerDeltaItem,
    LineageIdentification,
    PatchFindings,
    SecurityAssessment,
    ShardInfo,
    ThetaPanel,
)

# Safetensors は JSON ヘッダだけをコピーする。テンソル実体は読まない。
_HEADER_SLICE_CAP = 16 * 1024 * 1024
_FLOW_PREVIEW = 4
_LAYER_SAMPLE = 4
_RESIDUAL_RE = re.compile(r"(attn_output|ssm_out|ffn_down|resid)", re.IGNORECASE)
_LAYER_RE = re.compile(r"(?:blk\.|model\.layers\.)(\d+)")
_BLOCK_DEFS = (
    ("embed", "トークン埋め込み", "embedding"),
    ("ple", "N-gram / PLE 埋め込み", "embedding"),
    ("blocks", "ハイブリッド / Transformer ブロック群", "backbone"),
    ("norm", "最終正規化", "norm"),
    ("head", "LM ヘッド", "head"),
)


def _upsert_scope(scope: list[InspectionScopeArea], entry: InspectionScopeArea) -> None:
    for index, existing in enumerate(scope):
        if existing.area == entry.area:
            scope[index] = entry
            return
    scope.append(entry)


def _gguf_header_scope(shard_set: ShardSet | None, gf: GGUFFile | None) -> InspectionScopeArea:
    if shard_set is None:
        return InspectionScopeArea(
            area="gguf_header",
            state="complete" if gf is not None else "not_checked",
            checked=1 if gf is not None else 0,
            total=1,
            unit="shard",
            reasons=[] if gf else ["gguf header unavailable"],
        )
    present = len(shard_set.members)
    expected = present + len(shard_set.missing)
    state = "complete" if shard_set.complete and not shard_set.errors else "partial"
    reasons: list[str] = []
    reasons.extend(f"missing shard {path.name}" for path in shard_set.missing[:4])
    reasons.extend(f"shard error {path.name}" for path in list(shard_set.errors.keys())[:4])
    return InspectionScopeArea(
        area="gguf_header",
        state=state,
        checked=present,
        total=expected or present,
        unit="shard",
        reasons=reasons[:8],
    )


def _gguf_shards_scope(shard_set: ShardSet | None) -> InspectionScopeArea:
    if shard_set is None or not shard_set.is_split:
        return InspectionScopeArea(
            area="gguf_shards",
            state="not_applicable",
            checked=0,
            total=None,
            unit="shard",
            reasons=["not a split GGUF set"],
        )
    expected = len(shard_set.members) + len(shard_set.missing)
    checked = len(shard_set.members)
    state = "complete" if shard_set.complete else "partial"
    reasons = [f"missing {len(shard_set.missing)} shard(s)"] if shard_set.missing else []
    if shard_set.errors:
        reasons.append(f"{len(shard_set.errors)} shard read error(s)")
    return InspectionScopeArea(
        area="gguf_shards",
        state=state,
        checked=checked,
        total=expected,
        unit="shard",
        reasons=reasons[:8],
    )


def _safetensors_header_scope(mm: mmap.mmap) -> InspectionScopeArea:
    file_size = len(mm)
    if file_size < 8:
        return InspectionScopeArea(
            area="safetensors_header",
            state="not_checked",
            checked=0,
            total=None,
            unit="byte",
            reasons=["file shorter than safetensors length prefix"],
        )
    declared = int(struct.unpack("<Q", mm[:8])[0])
    header_span = 8 + max(0, declared)
    checked = min(file_size, header_span, 8 + _HEADER_SLICE_CAP)
    total = header_span
    state = "complete" if checked >= header_span else "partial"
    reasons: list[str] = []
    if header_span > 8 + _HEADER_SLICE_CAP:
        reasons.append(f"header JSON cap {_HEADER_SLICE_CAP}")
    if checked < header_span:
        reasons.append("header bytes truncated")
    return InspectionScopeArea(
        area="safetensors_header",
        state=state,
        checked=checked,
        total=total,
        unit="byte",
        reasons=reasons[:8],
    )


def _tensor_sample_scope(
    *,
    fmt: str,
    deep_verify: bool,
    shard_set: ShardSet | None,
    safetensors_meta: dict,
    tensor_sample: list[dict],
) -> InspectionScopeArea:
    if fmt == "safetensors":
        total = int(safetensors_meta.get("tensor_count") or 0)
        checked = len(tensor_sample)
        return InspectionScopeArea(
            area="tensor_sample",
            state="partial",
            checked=checked,
            total=total or None,
            unit="header_preview",
            reasons=["safetensors weights not hashed; header preview only"][:8],
        )
    if fmt != "gguf":
        return InspectionScopeArea(
            area="tensor_sample",
            state="not_applicable",
            checked=0,
            total=None,
            unit="tensor",
            reasons=[f"no tensor sampling for format {fmt}"],
        )
    total_tensors = shard_set.tensor_count() if shard_set is not None else 0
    sampled = len(tensor_sample)
    if deep_verify and shard_set is not None and shard_set.complete:
        return InspectionScopeArea(
            area="tensor_sample",
            state="complete",
            checked=total_tensors,
            total=total_tensors or None,
            unit="tensor",
            reasons=["Stage 2 blake2b on all present shard tensors"][:8],
        )
    return InspectionScopeArea(
        area="tensor_sample",
        state="partial",
        checked=sampled,
        total=total_tensors or None,
        unit="tensor_fingerprint",
        reasons=["Stage 1 sampled blake2b fingerprints only"][:8],
    )


def _looks_like_safetensors(head: bytes) -> bool:
    """True when a length prefix is followed by a JSON object.

    ``detect_format`` compares the 4-byte slice ``head[8:12]`` with ``b'{'``,
    so a real safetensors header is currently classified as ``unknown``.
    This check stays in the pipeline until that comparison is corrected.
    """
    if len(head) < 9:
        return False
    declared = struct.unpack("<Q", head[:8])[0]
    return 8 < declared < _HEADER_SLICE_CAP and head[8:9] == b"{"


def _read_safetensors_meta(mm: mmap.mmap) -> dict:
    """Copy at most the 16MiB header window. Tensor payloads stay on the mmap."""
    file_size = len(mm)
    if file_size < 8:
        return {}
    declared = struct.unpack("<Q", mm[:8])[0]
    take = min(file_size, 8 + max(0, int(declared)), 8 + _HEADER_SLICE_CAP)
    scanned = scan_safetensors_header(bytes(mm[:take]), file_size, max_header=_HEADER_SLICE_CAP)
    if not isinstance(scanned.metadata, dict):
        return {}
    return dict(scanned.metadata)


def _safetensors_tensor_sample(meta: dict) -> list[dict]:
    preview = meta.get("tensor_preview")
    sample: list[dict] = []
    if isinstance(preview, list):
        for item in preview[:32]:
            if not isinstance(item, dict):
                continue
            dtype = str(item.get("dtype") or "")
            sample.append({"name": str(item.get("name") or ""), "dtype": dtype, "type": dtype})
        return sample
    names = meta.get("tensor_names")
    if isinstance(names, list):
        return [{"name": str(name), "dtype": "", "type": ""} for name in names[:32]]
    return sample


def _classify_tensor_name(name: str) -> str:
    """Route a tensor onto embed / ple / blocks / norm / head.

    ``attn_output`` lives inside ``blk.*``, so it must not be treated as the LM head.
    """
    lower = name.lower()
    in_stack = "blk." in lower or "model.layers." in lower
    if "output_hc_norm" in lower:
        return "norm"
    if not in_stack and (
        "lm_head" in lower or lower.endswith("output.weight") or "output_hc_up" in lower or "output_hc_down" in lower
    ):
        return "head"
    if "ple_" in lower or "per_layer_token" in lower or "ngram" in lower:
        return "ple"
    if "token_embd" in lower or "embed_tokens" in lower:
        return "embed"
    if not in_stack and ("output_norm" in lower or re.search(r"(?:^|[./])norm(?:\.weight)?$", lower)):
        return "norm"
    if in_stack:
        return "blocks"
    if "norm" in lower:
        return "norm"
    return "blocks"


def _named_tensors(gf: GGUFFile | MergedTensors | None, safetensors_meta: dict | None) -> list[tuple[str, str]]:
    if gf is not None:
        return [(tensor.name, tensor.type_name) for tensor in gf.tensors]
    meta = safetensors_meta or {}
    preview = meta.get("tensor_preview")
    named: list[tuple[str, str]] = []
    if isinstance(preview, list):
        for item in preview:
            if isinstance(item, dict) and item.get("name"):
                named.append((str(item["name"]), str(item.get("dtype") or "")))
        if named:
            return named
    names = meta.get("tensor_names")
    if isinstance(names, list):
        return [(str(name), "") for name in names if isinstance(name, str)]
    return []


def _quant_summary(type_names: list[str]) -> str:
    counts: dict[str, int] = {}
    for type_name in type_names:
        if type_name:
            counts[type_name] = counts.get(type_name, 0) + 1
    ordered = sorted(counts, key=lambda key: (-counts[key], key))
    return " / ".join(ordered[:4])


def _layer_range(names: list[str]) -> str:
    layers = [int(match.group(1)) for name in names if (match := _LAYER_RE.search(name))]
    if not layers:
        return ""
    lo, hi = min(layers), max(layers)
    if lo == hi:
        return f"L{lo:02d}"
    return f"L{lo:02d}–L{hi:02d}"


def _patch_status(block_id: str, patch: PatchFindings) -> str:
    if patch == PatchFindings.abliteration_signature and block_id == "blocks":
        return "modified"
    if patch in (PatchFindings.ja_vocab_patch, PatchFindings.lora_baked_head) and block_id == "head":
        return "modified"
    if patch == PatchFindings.unknown_tensor_delta and block_id == "blocks":
        return "warning"
    return "clean"


def _worse_status(current: str, incoming: str) -> str:
    rank = {"clean": 0, "warning": 1, "modified": 2}
    if rank.get(incoming, 0) > rank.get(current, 0):
        return incoming
    return current


def _badges_for(block_id: str, patch: PatchFindings) -> list[str]:
    # 既存画面は blocks と head の両方に同じバッジを出していた。
    badges: list[str] = []
    if patch == PatchFindings.abliteration_signature and block_id in ("blocks", "head"):
        badges.append("無検閲痕跡")
    if patch == PatchFindings.ja_vocab_patch and block_id in ("blocks", "head"):
        badges.append("日本語語彙パッチ")
    return badges


def _block_copy(
    block_id: str,
    count: int,
    status: str,
    patch: PatchFindings,
    quant: str,
    layer_range: str,
) -> tuple[str, str]:
    if count == 0:
        return (
            "該当テンソルは検出されませんでした",
            "ヘッダ上にこのブロックへ分類できるテンソルがありません",
        )
    quant_bit = quant or "型情報なし"
    span = layer_range or "層範囲なし"
    if block_id == "blocks" and status == "modified" and patch == PatchFindings.abliteration_signature:
        return (
            f"{span} の残差書き戻し層に拒否方向射影の低下を検出",
            f"テンソル {count} 本 / {quant_bit}",
        )
    if block_id == "head" and status == "modified":
        return (
            "LM ヘッドに出力分布を変えるパッチ痕跡があります",
            f"テンソル {count} 本 / {quant_bit}",
        )
    if status == "warning":
        return (
            "標準レイアウトから外れたテンソルを含みます",
            f"テンソル {count} 本 / {quant_bit}",
        )
    if block_id == "blocks":
        return (f"{span} を静的分類（{count} 本）", f"量子化 {quant_bit}")
    return (f"{count} 本を静的分類", f"量子化 {quant_bit}")


def _build_flow(
    gf: GGUFFile | MergedTensors | None,
    sparkline: list[float],
    patch: PatchFindings,
    safetensors_meta: dict | None = None,
) -> list[BlockNode]:
    """Five architecture blocks filled from real tensor names, not from a forward pass."""
    named = _named_tensors(gf, safetensors_meta)
    buckets: dict[str, list[tuple[str, str]]] = {block_id: [] for block_id, _label, _cat in _BLOCK_DEFS}
    for name, type_name in named:
        buckets[_classify_tensor_name(name)].append((name, type_name))
    custom: set[str] = set()
    raw_custom = (safetensors_meta or {}).get("custom_tensors")
    if isinstance(raw_custom, list):
        custom = {str(name) for name in raw_custom}
    nodes: list[BlockNode] = []
    for block_id, label, category in _BLOCK_DEFS:
        rows = buckets[block_id]
        names = [name for name, _type_name in rows]
        status = _patch_status(block_id, patch)
        if any(name in custom for name in names):
            status = _worse_status(status, "warning")
        quant = _quant_summary([type_name for _name, type_name in rows])
        layer_range = _layer_range(names)
        summary, evidence = _block_copy(block_id, len(rows), status, patch, quant, layer_range)
        nodes.append(
            BlockNode(
                id=block_id,
                label=label,
                category=category,
                layer_range=layer_range,
                tensor_count=len(rows),
                quant_summary=quant,
                status=status,
                badges=_badges_for(block_id, patch),
                sparkline=list(sparkline) if block_id == "blocks" else [],
                tensors_preview=names[:_FLOW_PREVIEW],
                summary=summary,
                evidence=evidence,
            )
        )
    return nodes


def _build_layer_deltas(
    gf: GGUFFile | MergedTensors | None,
    projections: dict[int, float],
    patch: PatchFindings,
    floor: float = 0.02,
) -> list[LayerDeltaItem]:
    """One item per block layer. No GGUF tensors means an empty list, not an error.

    Refusal flags come from measured projection keyed by layer. Unmeasured
    layers keep ``refusal_projection=None``. ``patch`` only marks an
    unknown-delta layer that also carries a custom tensor name. ``floor`` is
    ``patch_probes.projection_floor`` for the model's residual width.
    """
    if gf is None:
        return []
    grouped: dict[int, list[str]] = {}
    for tensor in gf.tensors:
        match = _LAYER_RE.search(tensor.name)
        if not match:
            continue
        grouped.setdefault(int(match.group(1)), []).append(tensor.name)
    deltas: list[LayerDeltaItem] = []
    for layer in sorted(grouped):
        names = grouped[layer]
        residual = [name for name in names if _RESIDUAL_RE.search(name)]
        projection = projections.get(layer)
        # patch_probes が拒否射影欠落とみなす閾値。未計測の欠測は 0 扱いにしない。
        flagged = projection is not None and projection < floor
        custom_hit = patch == PatchFindings.unknown_tensor_delta and any("custom" in name.lower() for name in names)
        if projection is None:
            refusal = None
            delta_score = 0.0
        else:
            refusal = round(float(projection), 3)
            delta_score = round(max(0.0, 1.0 - float(projection)), 3)
        if flagged:
            status = "modified"
            tags = ["残差書き戻し", "無検閲兆候"]
            modified_tensors = len(residual) or 1
        elif custom_hit:
            status = "warning"
            tags = ["未登録テンソル"]
            modified_tensors = 0
        else:
            status = "clean"
            tags = []
            modified_tensors = 0
        deltas.append(
            LayerDeltaItem(
                layer=layer,
                block_id="blocks",
                tensor_count=len(names),
                modified_tensors=modified_tensors,
                refusal_projection=refusal,
                delta_score=delta_score,
                status=status,
                tags=tags,
                sample_tensors=(residual or names)[:_LAYER_SAMPLE],
            )
        )
    return deltas


def _merge_theta_lineage(
    lineage: LineageIdentification,
    dna_lineage: DnaLineageResult,
    theta: ThetaPanel,
) -> LineageIdentification:
    """Theta が近傍を返したときだけ、未同定の系統を 128D 照合で埋める。"""
    if theta.status != "ok" or not theta.neighbors:
        return lineage
    if lineage == LineageIdentification.unknown_lineage:
        lineage = LineageIdentification.theta_cluster_match
    if dna_lineage.primary_match:
        return lineage
    candidates: list[DnaCandidate] = []
    for neighbor in theta.neighbors:
        raw_pct = neighbor.get("similarity_pct", 0.0)
        try:
            pct = float(raw_pct)
        except (TypeError, ValueError):
            pct = 0.0
        if pct < 0.0:
            pct = 0.0
        elif pct > 100.0:
            pct = 100.0
        model_id = str(neighbor.get("model_id") or "")
        candidates.append(
            DnaCandidate(
                model_id=model_id,
                similarity_pct=pct,
                method="theta_cosine",
                evidence=f"{neighbor.get('domain', '')} / {neighbor.get('task_group', '')} / {neighbor.get('model_type', '')}",
            )
        )
    top = theta.neighbors[0]
    dna_lineage.top_candidates = candidates
    dna_lineage.primary_match = str(top.get("model_id") or "")
    try:
        primary_pct = float(top.get("similarity_pct") or 0.0)
    except (TypeError, ValueError):
        primary_pct = 0.0
    dna_lineage.primary_pct = min(100.0, max(0.0, primary_pct))
    dna_lineage.method_summary = "theta_cosine"
    return lineage


def _is_secondary_shard(path: Path) -> bool:
    parsed = parse_shard_suffix(path)
    return parsed is not None and parsed[0] > 1 and parsed[1] > 1


def _shard_metadata(gf: GGUFFile, shard_set: ShardSet, path: Path, notes: list[str]) -> dict:
    """Model-level metadata for the whole split set (tensor counts and quant histogram of every shard)."""
    arch_val = gf.metadata.get("general.architecture")
    is_secondary = shard_set.is_split and _is_secondary_shard(path)
    # 第2シャード以降を単体で開くと architecture が欠ける。第1シャードのヘッダで補う。
    if is_secondary and not arch_val:
        arch_val = shard_set.metadata_value("general.architecture")
        if not arch_val:
            notes.append("第1シャードのアーキテクチャ補完に失敗: 第1シャードが無いか読めません")
    meta: dict = {
        "tensor_count": shard_set.tensor_count(),
        "quant_hist": shard_set.quant_hist(),
        "architecture": arch_val,
    }
    if shard_set.is_split:
        meta["shard_tensor_counts"] = {m.path.name: len(m.gf.tensors) for m in shard_set.members}
    if shard_set.missing:
        meta["missing_shards"] = [p.name for p in shard_set.missing]
    if is_secondary:
        meta["shard_role"] = "secondary_shard"
        notes.append("第2シャード以降を単体指定: 第1シャードからアーキテクチャ・全体構成を補完")
    if str(arch_val or "").lower() == "controlvector":
        meta["role"] = "refusal_controlvector"
    return meta


def _raise_if_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise InterruptedError("cancelled")


def analyze_path(
    path: str,
    *,
    ref_db: dict | None = None,
    deep_verify: bool = False,
    on_progress: Callable[[float, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> InspectionJobResult:
    job_id = str(uuid.uuid4())
    handle = GuardedHandle.open(path)
    notes: list[str] = []
    mm = None
    try:
        p = handle.path
        shard_paths = discover_shard_siblings(p)
        shard_info = ShardInfo(
            paths=[str(sp) for sp in shard_paths],
            combined_bytes=combined_shard_bytes(shard_paths),
            split_count=len(shard_paths),
        )
        mm = handle.mmap()
        with p.open("rb") as f:
            head = f.read(16)
        fmt = detect_format(p, head)
        if fmt == "unknown" and _looks_like_safetensors(head):
            fmt = "safetensors"
        # GGUF 以外でヘッダを読むのは safetensors だけ。16MiB で切る。
        safetensors_meta: dict = _read_safetensors_meta(mm) if fmt == "safetensors" else {}
        # 分割 GGUF は全シャードのヘッダを 1 回だけ読み、検疫・系統・プローブで共有する。
        shard_set: ShardSet | None = open_shard_set(p) if fmt == "gguf" else None
        selected_member = shard_set.selected_member() if shard_set is not None else None
        gf: GGUFFile | None = selected_member.gf if selected_member is not None else None
        inspection_scope: list[InspectionScopeArea] = []
        security, sec_notes = run_security_guard(p, mm, shard_set=shard_set, scope=inspection_scope)
        notes.extend(sec_notes)
        if fmt == "gguf":
            _upsert_scope(inspection_scope, _gguf_header_scope(shard_set, gf))
            _upsert_scope(inspection_scope, _gguf_shards_scope(shard_set))
        elif fmt == "safetensors":
            _upsert_scope(inspection_scope, _safetensors_header_scope(mm))
        coverage = Coverage.unsupported_format
        capability = Capability.pickle_guard_only
        if fmt == "gguf":
            if gf is not None:
                coverage = Coverage.header_and_sampled_layers
                capability = Capability.tier1_gguf_only
            else:
                if shard_set is not None:
                    notes.extend(msg for err_path, msg in shard_set.errors.items() if err_path == p.resolve())
                coverage = Coverage.header_only
        elif fmt == "safetensors":
            coverage = Coverage.header_only
            capability = Capability.tier1_and_theta
        elif fmt in ("pickle", "pickle_legacy"):
            coverage = Coverage.header_only
            capability = Capability.pickle_guard_only

        views_cm = mapped_views(shard_set, mm) if shard_set is not None and gf is not None else nullcontext([])
        with views_cm as views:
            shard_maps = {Path(view_gf.path).resolve(): view_mm for view_gf, view_mm in views}
            lineage, tensor_sample, dna_lineage, lin_notes = scan_lineage(
                p,
                mm,
                gf,
                ref_db=ref_db,
                deep_verify=deep_verify,
                structure_anomaly=(security == SecurityAssessment.structure_anomaly),
                safetensors_meta=safetensors_meta,
                on_progress=on_progress,
                cancel_check=cancel_check,
                shard_set=shard_set,
                shard_maps=shard_maps,
            )
            notes.extend(lin_notes)
            # ハッシュ後の各プローブは数秒かかる。キャンセル直後に次ジョブと重ならないよう区切りで見る。
            _raise_if_cancelled(cancel_check)
            patch, sparkline, layer_projections, patch_notes = scan_patches_by_layer(p, mm, gf, shards=views or None)
            notes.extend(patch_notes)
            projection_cut = projection_floor(model_hidden_size(views or ([(gf, mm)] if gf else [])))
            _raise_if_cancelled(cancel_check)
            experts, expert_summary = map_experts(gf, mm, shards=views or None) if gf else ([], ExpertAnalysisSummary())
            _raise_if_cancelled(cancel_check)
        # キャンセルは InterruptedError のまま出す。finally が mmap とハンドルを閉じる。
        theta = run_theta_panel(
            p,
            fmt,
            deep_verify=deep_verify,
            on_progress=on_progress,
            cancel_check=cancel_check,
        )
        # safetensors は Theta が ok / ready のあいだ Tier 1+Theta。unavailable のときだけ下げる。
        if theta.status == "unavailable" and capability == Capability.tier1_and_theta:
            capability = Capability.tier1_gguf_only
        lineage = _merge_theta_lineage(lineage, dna_lineage, theta)

        meta: dict = {}
        tensor_view: GGUFFile | MergedTensors | None = gf
        if gf and shard_set is not None:
            meta = _shard_metadata(gf, shard_set, p, notes)
            notes.extend(shard_set.coverage_notes())
            tensor_view = shard_set.merged()
        elif safetensors_meta:
            meta = dict(safetensors_meta)
            tensor_sample = _safetensors_tensor_sample(safetensors_meta)

        axes = FiveAxisReport(
            coverage=coverage,
            security_assessment=security,
            lineage_identification=lineage,
            patch_findings=patch,
            capability=capability,
        )
        status = JobStatus.completed
        if security == SecurityAssessment.malicious_opcode_detected:
            status = JobStatus.failed

        guard_report = handle.verify_unchanged()
        _upsert_scope(
            inspection_scope,
            _tensor_sample_scope(
                fmt=fmt,
                deep_verify=deep_verify,
                shard_set=shard_set,
                safetensors_meta=safetensors_meta,
                tensor_sample=tensor_sample,
            ),
        )
        sec_inspection = build_security_inspection(
            gf=tensor_view,
            security=security,
            patch=patch,
            dna_lineage=dna_lineage,
            sec_notes=sec_notes,
            patch_notes=patch_notes,
            guard_ok=bool(guard_report.get("unchanged")),
            safetensors_meta=safetensors_meta,
            refusal_measured=bool(layer_projections),
            scope=inspection_scope,
        )
        stage = "stage2_full" if deep_verify else "stage1_sampled"
        shards_complete = shard_set is None or shard_set.complete
        cov = axes.coverage
        if deep_verify and gf:
            # 欠損・読込失敗シャードのテンソルはハッシュしていない。全量検証済みとは表示しない。
            cov = Coverage.full_tensors if shards_complete else Coverage.partial
            if not shards_complete:
                notes.append("Stage 2: 欠損または読込失敗のシャードがあるため coverage=partial（存在シャードのみ全量検証）")
        if deep_verify and gf:
            axes = FiveAxisReport(
                coverage=cov,
                security_assessment=axes.security_assessment,
                lineage_identification=axes.lineage_identification,
                patch_findings=axes.patch_findings,
                capability=axes.capability,
            )
        supply_chain = inspect_supply_chain(
            p,
            fmt=fmt,
            shard_set=shard_set,
            gf=gf,
            safetensors_meta=safetensors_meta or None,
            security=security,
            sec_notes=sec_notes,
            scope_out=inspection_scope,
        )
        return InspectionJobResult(
            job_id=job_id,
            job={"status": status.value},
            analysis_stage=stage,
            can_deep_verify=not deep_verify,
            shard_info=shard_info,
            axes=axes,
            dna_lineage=dna_lineage,
            metadata=meta,
            tensors_sample=tensor_sample,
            flow=_build_flow(tensor_view, sparkline, patch, safetensors_meta or None),
            layer_deltas=_build_layer_deltas(tensor_view, layer_projections, patch, projection_cut),
            experts=experts[:256],
            expert_summary=expert_summary,
            security_inspection=sec_inspection,
            theta=theta,
            file_guard=guard_report,
            supply_chain=supply_chain,
            inspection_scope=inspection_scope,
            notes=notes,
        )
    finally:
        if mm is not None:
            mm.close()
        handle.close()
