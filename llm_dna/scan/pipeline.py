from __future__ import annotations

import mmap
import re
import struct
import uuid
from collections.abc import Callable
from pathlib import Path

from llm_dna.guard.file_guard import GuardedHandle
from llm_dna.guard.safetensors_scan import scan_safetensors_header
from llm_dna.parsers.gguf_reader import GGUFFile
from llm_dna.parsers.gguf_shard import combined_shard_bytes, discover_shard_siblings
from llm_dna.scan.dna_diff import scan_lineage
from llm_dna.scan.expert_genre import map_experts
from llm_dna.scan.patch_probes import scan_patches_by_layer
from llm_dna.scan.security import detect_format, run_security_guard
from llm_dna.scan.security_audit import build_security_inspection
from llm_dna.scan.theta_adapter import run_theta_panel
from llm_dna.schema.report import (
    BlockNode,
    Capability,
    Coverage,
    DnaCandidate,
    DnaLineageResult,
    ExpertAnalysisSummary,
    FiveAxisReport,
    InspectionJobResult,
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


def _named_tensors(gf: GGUFFile | None, safetensors_meta: dict | None) -> list[tuple[str, str]]:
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
    gf: GGUFFile | None,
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
    gf: GGUFFile | None,
    projections: dict[int, float],
    patch: PatchFindings,
) -> list[LayerDeltaItem]:
    """One item per block layer. No GGUF tensors means an empty list, not an error.

    Refusal flags come from measured projection keyed by layer. Unmeasured
    layers keep ``refusal_projection=None``. ``patch`` only marks an
    unknown-delta layer that also carries a custom tensor name.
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
        flagged = projection is not None and projection < 0.02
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


def _architecture_from_primary_shard(shard_path: Path) -> tuple[object, str | None]:
    """第1シャードのヘッダだけ読む。重みは実行しない。"""
    try:
        return GGUFFile(shard_path).metadata.get("general.architecture"), None
    except (OSError, ValueError) as exc:
        return None, str(exc)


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
        security, sec_notes = run_security_guard(p, mm)
        notes.extend(sec_notes)
        gf: GGUFFile | None = None
        coverage = Coverage.unsupported_format
        capability = Capability.pickle_guard_only
        if fmt == "gguf":
            try:
                gf = GGUFFile(p)
                coverage = Coverage.header_and_sampled_layers
                capability = Capability.tier1_gguf_only
            except ValueError as exc:
                notes.append(str(exc))
                coverage = Coverage.header_only
        elif fmt == "safetensors":
            coverage = Coverage.header_only
            capability = Capability.tier1_and_theta
        elif fmt == "pickle":
            coverage = Coverage.header_only
            capability = Capability.pickle_guard_only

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
        )
        notes.extend(lin_notes)
        # ハッシュ後の各プローブは数秒かかる。キャンセル直後に次ジョブと重ならないよう区切りで見る。
        _raise_if_cancelled(cancel_check)
        patch, sparkline, layer_projections, patch_notes = scan_patches_by_layer(p, mm, gf)
        notes.extend(patch_notes)
        _raise_if_cancelled(cancel_check)
        experts, expert_summary = map_experts(gf, mm) if gf else ([], ExpertAnalysisSummary())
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
        if gf:
            arch_val = gf.metadata.get("general.architecture")
            # 第2シャード以降を単体で開くと architecture が欠ける。第1シャードのヘッダで補う。
            if len(shard_paths) > 1 and p.resolve() != shard_paths[0].resolve():
                if not arch_val:
                    recovered, err = _architecture_from_primary_shard(shard_paths[0])
                    if err:
                        notes.append(f"第1シャードのアーキテクチャ補完に失敗: {err}")
                    elif recovered:
                        arch_val = recovered
                meta_is_secondary = True
            else:
                meta_is_secondary = False
            meta = {
                "tensor_count": len(gf.tensors),
                "quant_hist": gf.by_type(),
                "architecture": arch_val,
            }
            if meta_is_secondary:
                meta["shard_role"] = "secondary_shard"
                notes.append("第2シャード以降を単体指定: 第1シャードからアーキテクチャ・全体構成を補完")
            if str(arch_val or "").lower() == "controlvector":
                meta["role"] = "refusal_controlvector"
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
        sec_inspection = build_security_inspection(
            gf=gf,
            security=security,
            patch=patch,
            dna_lineage=dna_lineage,
            sec_notes=sec_notes,
            patch_notes=patch_notes,
            guard_ok=bool(guard_report.get("unchanged")),
            safetensors_meta=safetensors_meta,
        )
        stage = "stage2_full" if deep_verify else "stage1_sampled"
        cov = Coverage.full_tensors if deep_verify and gf else axes.coverage
        if deep_verify and gf:
            axes = FiveAxisReport(
                coverage=cov,
                security_assessment=axes.security_assessment,
                lineage_identification=axes.lineage_identification,
                patch_findings=axes.patch_findings,
                capability=axes.capability,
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
            flow=_build_flow(gf, sparkline, patch, safetensors_meta or None),
            layer_deltas=_build_layer_deltas(gf, layer_projections, patch),
            experts=experts[:256],
            expert_summary=expert_summary,
            security_inspection=sec_inspection,
            theta=theta,
            file_guard=guard_report,
            notes=notes,
        )
    finally:
        if mm is not None:
            mm.close()
        handle.close()
