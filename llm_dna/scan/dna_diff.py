from __future__ import annotations

import json
import math
import mmap
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from llm_dna.parsers.gguf_reader import GGUFFile, TensorInfo
from llm_dna.parsers.gguf_shard import combined_shard_bytes, discover_shard_siblings
from llm_dna.paths import references_dir
from llm_dna.references.store import load_user_db
from llm_dna.schema.report import (
    DnaCandidate,
    DnaCompositionSegment,
    DnaLineageResult,
    LineageIdentification,
)

RESIDUAL_TOKENS = ("attn_output", "ssm_out", "ffn_down", "resid")
HEAD_TOKENS = ("output.weight", "lm_head", "token_embd")
# 合計がこの値以下なら従来どおり最大 400 テンソルを全部ハッシュする。
MAX_HASH_BYTES = 64 * 1024 * 1024
MAX_SINGLE_TENSOR_BYTES = 8 * 1024 * 1024
# Stage 2 のハッシュ部分が占める進捗の上限（残りは後段のプローブ用）。
STAGE2_HASH_PROGRESS_PCT = 95.0


class _DeepHashProgress:
    """Stage 2 のチャンク単位の進捗とキャンセル。

    ``blake2b_streaming`` は 4MiB を読むたびに ``cancel`` と ``on_chunk`` を呼ぶ。
    26.8GB の単一テンソル（分割 GGUF の第 2 シャード）でもチャンクごとに止められ、進捗も進む。
    """

    def __init__(
        self,
        total_bytes: int,
        on_progress: Callable[[float, int, str], None] | None,
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        self.total_bytes = max(1, total_bytes)
        self.on_progress = on_progress
        self.cancel_check = cancel_check
        self.bytes_done = 0
        self.label = ""

    def raise_if_cancelled(self) -> bool:
        # 途中まで計算したハッシュを結果に混ぜないよう、None ではなく例外で抜ける。
        if self.cancel_check is not None and self.cancel_check():
            raise InterruptedError("cancelled")
        return False

    def add_chunk(self, nbytes: int) -> None:
        self.bytes_done += max(0, nbytes)
        if self.on_progress is None:
            return
        pct = (self.bytes_done / self.total_bytes) * STAGE2_HASH_PROGRESS_PCT
        self.on_progress(min(99.0, max(1.0, pct)), self.bytes_done, self.label)


def load_reference_db(ref_path: Path | None = None) -> dict[str, Any]:
    path = ref_path or (references_dir() / "fingerprints.json")
    if not path.is_file():
        data: dict[str, Any] = {"models": {}, "bases": {}}
    else:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, dict) else {"models": {}, "bases": {}}
        except json.JSONDecodeError:
            data = {"models": {}, "bases": {}}
    models = dict(data.get("models") or {})
    bases = dict(data.get("bases") or {})
    user_db = load_user_db()
    for model_id, spec in (user_db.get("models") or {}).items():
        if isinstance(spec, dict):
            merged = dict(spec)
            merged["source"] = "user"
            models[model_id] = merged
    out = dict(data)
    out["models"] = models
    out["bases"] = bases
    return out


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _ratio_closeness(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    hi = max(a, b)
    lo = min(a, b)
    return lo / hi


def _score_structure(
    *,
    arch: str,
    tensor_count: int,
    file_size: int,
    quant_bytes: dict[str, float],
    models: dict[str, dict[str, Any]],
) -> list[DnaCandidate]:
    out: list[DnaCandidate] = []
    for model_id, spec in models.items():
        ref_arch = str(spec.get("arch") or "")
        ref_tensors = int(spec.get("tensors") or 0)
        ref_bytes = int(spec.get("bytes") or 0)
        ref_qbytes = {str(k): float(v) for k, v in (spec.get("expert_bytes") or {}).items()}

        arch_s = 1.0 if (arch and ref_arch and arch.lower() == ref_arch.lower()) else 0.0
        tens_s = _ratio_closeness(tensor_count, ref_tensors)
        size_s = _ratio_closeness(file_size, ref_bytes)
        q_s = _cosine_dict(quant_bytes, ref_qbytes) if quant_bytes and ref_qbytes else 0.0

        # Weighted structural similarity (clearly labeled as quant_structure, never exact hash match)
        score = (0.35 * arch_s + 0.25 * tens_s + 0.25 * q_s + 0.15 * size_s) * 100.0
        if score < 5.0:
            continue
        evidence = (
            f"arch={'一致' if arch_s else '不一致'}({arch or '?'}/{ref_arch}), "
            f"tensors={tensor_count}/{ref_tensors}, quant_cos={q_s:.2f}"
        )
        out.append(
            DnaCandidate(
                model_id=model_id,
                repo=str(spec.get("repo") or ""),
                similarity_pct=round(score, 1),
                method="quant_structure",
                matched_tensors=0,
                total_tensors=tensor_count,
                evidence=evidence,
            )
        )
    out.sort(key=lambda c: c.similarity_pct, reverse=True)
    return out[:5]


def _record_digest(
    t: TensorInfo, digest: str, observed: dict[str, str], samples: list[dict]
) -> None:
    observed[t.name] = digest
    if len(samples) < 32:
        samples.append({"name": t.name, "blake2b": digest, "type": t.type_name})


def _hash_budgeted_mmap(
    gf: GGUFFile,
    mm: mmap.mmap,
    budgeted: bool,
    observed: dict[str, str],
    samples: list[dict],
) -> None:
    """Stage 1: 最大 400 本、巨大ファイルは合計 64MiB までを mmap で読む。"""
    hashed_bytes = 0
    for t in gf.tensors:
        if len(observed) >= 400:
            break
        nb = gf.effective_bytes(t) or 0
        if budgeted:
            if hashed_bytes >= MAX_HASH_BYTES:
                break
            if nb > MAX_SINGLE_TENSOR_BYTES:
                continue
        digest = gf.blake2b_tensor(mm, t)
        if digest is None:
            continue
        _record_digest(t, digest, observed, samples)
        hashed_bytes += nb


def _hash_all_streaming(
    gf: GGUFFile,
    fh: BinaryIO,
    progress: _DeepHashProgress,
    observed: dict[str, str],
    samples: list[dict],
) -> None:
    """Stage 2: 全テンソルを 4MiB 読みでハッシュする。キャンセルは InterruptedError。"""
    for t in gf.tensors:
        progress.raise_if_cancelled()
        progress.label = t.name
        digest = gf.blake2b_tensor_stream(
            fh, t, cancel=progress.raise_if_cancelled, on_chunk=progress.add_chunk
        )
        if digest is None:
            continue
        _record_digest(t, digest, observed, samples)


def scan_lineage(
    path: Path,
    mm: mmap.mmap,
    gf: GGUFFile | None,
    *,
    ref_db: dict[str, Any] | None = None,
    deep_verify: bool = False,
    structure_anomaly: bool = False,
    safetensors_meta: dict[str, Any] | None = None,
    on_progress: Callable[[float, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[LineageIdentification, list[dict], DnaLineageResult, list[str]]:
    notes: list[str] = []
    samples: list[dict] = []

    # 壊れた .gguf.part 等では構造類似のフォールバックを出さない。
    if structure_anomaly:
        return (
            LineageIdentification.unknown_lineage,
            samples,
            DnaLineageResult(
                primary_match=None,
                primary_pct=0.0,
                method_summary="aborted_structure_anomaly",
                top_candidates=[],
                composition=[],
            ),
            ["構造異常のため DNA 構造鑑定を中止（誤判定防止）"],
        )

    db = ref_db if ref_db is not None else load_reference_db()

    if gf is None:
        meta = safetensors_meta or {}
        if meta.get("model_role") == "draft_speculative_module":
            header_meta = meta.get("header_metadata") or {}
            if not isinstance(header_meta, dict):
                header_meta = {}
            fmt_tag = str(header_meta.get("format") or "dflash2")
            return (
                LineageIdentification.unknown_lineage,
                samples,
                DnaLineageResult(
                    primary_match=f"draft/{fmt_tag}",
                    primary_pct=100.0,
                    method_summary="draft_module",
                    top_candidates=[],
                    composition=[],
                ),
                [f"DNA: 投機的デコード draft モジュール ({fmt_tag}) — LLM 本体系統 DB 対象外"],
            )
        return (
            LineageIdentification.unknown_lineage,
            samples,
            DnaLineageResult(method_summary="unsupported_for_tier1_gguf"),
            notes,
        )

    arch = str(gf.metadata.get("general.architecture") or "")
    arch_lower = arch.lower()
    if arch_lower == "clip":
        notes.append("DNA: CLIP/mmproj encoder — LLM 構造 DB 対象外")
        return (
            LineageIdentification.unknown_lineage,
            samples,
            DnaLineageResult(
                primary_match="clip/mmproj",
                primary_pct=100.0,
                method_summary="vision_projector",
                top_candidates=[],
            ),
            notes,
        )
    if arch_lower == "controlvector":
        notes.append("DNA: controlvector refusal-direction pack — 系統 DB 対象外")
        return (
            LineageIdentification.unknown_lineage,
            samples,
            DnaLineageResult(
                primary_match="controlvector/refusal-direction",
                primary_pct=100.0,
                method_summary="controlvector",
                top_candidates=[],
            ),
            notes,
        )

    shard_paths = discover_shard_siblings(path) if path.is_file() else []
    effective_file_size = combined_shard_bytes(shard_paths) if shard_paths else gf.file_size
    if effective_file_size <= 0:
        effective_file_size = gf.file_size
    combined_tensors = len(gf.tensors)
    # 兄弟シャード分を先に積み、直後の自ファイル加算でリセットしない。
    quant_bytes: dict[str, float] = {}
    if len(shard_paths) > 1:
        extra = 0
        primary = shard_paths[0]
        current_resolved = path.resolve()
        primary_resolved = primary.resolve()
        borrowed_arch = False
        borrowed_quant = False
        for sp in shard_paths:
            if sp.resolve() == current_resolved:
                continue
            try:
                sibling = GGUFFile(sp)
            except (ValueError, OSError) as exc:
                # 壊れた兄弟は件数と量子化だけ飛ばすが、黙殺せずノートへ残す。
                notes.append(f"shard warning: skipped {sp.name} ({exc})")
                continue
            extra += len(sibling.tensors)
            if sp.resolve() == primary_resolved:
                borrowed_quant = True
                if not arch:
                    recovered = str(sibling.metadata.get("general.architecture") or "")
                    if recovered:
                        arch = recovered
                        borrowed_arch = True
            for sib in sibling.tensors:
                sib_bytes = sibling.effective_bytes(sib) or 0
                quant_bytes[sib.type_name] = quant_bytes.get(sib.type_name, 0.0) + float(sib_bytes)
        combined_tensors += extra
        notes.append(f"shard merge: {len(shard_paths)} parts, {combined_tensors} tensors, {effective_file_size} bytes")
        if current_resolved != primary_resolved and (borrowed_arch or borrowed_quant):
            if borrowed_arch:
                notes.append("二次シャードのため shard 1 から architecture と量子化構成を補完")
            else:
                notes.append("二次シャードのため shard 1 から量子化構成を補完")

    # 量子化構成は全テンソル。ハッシュだけ、合計が上限を超えたファイルで読み取りを切る。
    # total_tensor_bytes は今開いているファイルだけ。ハッシュ予算と Stage 2 進捗の分母。
    observed: dict[str, str] = {}
    total_tensor_bytes = 0
    for t in gf.tensors:
        nb = gf.effective_bytes(t) or 0
        total_tensor_bytes += nb
        quant_bytes[t.type_name] = quant_bytes.get(t.type_name, 0.0) + float(nb)

    budgeted = not deep_verify and total_tensor_bytes > MAX_HASH_BYTES
    if deep_verify:
        progress = _DeepHashProgress(total_tensor_bytes, on_progress, cancel_check)
        # mmap 全走査は触れた全ページがワーキングセットに載り、51GB ファイルでは空き RAM をほぼ使い切る。
        with path.open("rb") as fh:
            _hash_all_streaming(gf, fh, progress, observed, samples)
    else:
        _hash_budgeted_mmap(gf, mm, budgeted, observed, samples)
    if budgeted:
        notes.append("巨大ファイルのため blake2b を合計 64MiB・単一 8MiB 以下に制限（量子化構成は全テンソル）")

    # 1) Tensor blake2b exact hash matching against bases + models[*].tensor_hashes
    hash_tables: dict[str, tuple[str, dict[str, str]]] = {}
    for base_id, tbl in (db.get("bases") or {}).items():
        if isinstance(tbl, dict) and tbl:
            hash_tables[base_id] = ("", {str(k): str(v) for k, v in tbl.items()})
    for model_id, spec in (db.get("models") or {}).items():
        th = spec.get("tensor_hashes") if isinstance(spec, dict) else None
        if isinstance(th, dict) and th:
            hash_tables[model_id] = (str(spec.get("repo") or ""), {str(k): str(v) for k, v in th.items()})

    hash_candidates: list[DnaCandidate] = []
    best_breakdown: dict[str, int] = {}
    total_checked = len(observed)

    for model_id, (repo, table) in hash_tables.items():
        matched = 0
        residual_diff = 0
        head_diff = 0
        other_diff = 0
        comparable = 0
        for tname, digest in observed.items():
            exp = table.get(tname)
            if exp is None:
                continue
            comparable += 1
            if exp == digest:
                matched += 1
            elif any(tok in tname for tok in RESIDUAL_TOKENS):
                residual_diff += 1
            elif any(tok in tname for tok in HEAD_TOKENS):
                head_diff += 1
            else:
                other_diff += 1
        if comparable == 0:
            continue
        pct = round((matched / comparable) * 100.0, 1)
        cand = DnaCandidate(
            model_id=model_id,
            repo=repo,
            similarity_pct=pct,
            method="tensor_blake2b",
            matched_tensors=matched,
            total_tensors=comparable,
            evidence=f"blake2b 一致 {matched}/{comparable} (残差差分 {residual_diff}, Head差分 {head_diff}, 他 {other_diff})",
        )
        hash_candidates.append(cand)
        if not best_breakdown or matched > best_breakdown.get("matched", -1):
            best_breakdown = {
                "model_id": model_id,
                "matched": matched,
                "comparable": comparable,
                "residual_diff": residual_diff,
                "head_diff": head_diff,
                "other_diff": other_diff,
            }

    hash_candidates.sort(key=lambda c: c.similarity_pct, reverse=True)

    # 2) Structural / quantization-geometry similarity (always available for strata-imported models)
    struct_candidates = _score_structure(
        arch=arch,
        tensor_count=combined_tensors,
        file_size=effective_file_size,
        quant_bytes=quant_bytes,
        models=db.get("models") or {},
    )

    # Merge top candidates (prefer exact hash hits first, then structural matches)
    seen: set[str] = set()
    merged: list[DnaCandidate] = []
    for c in hash_candidates + struct_candidates:
        if c.model_id in seen:
            continue
        seen.add(c.model_id)
        merged.append(c)
        if len(merged) >= 5:
            break

    # Build composition bar & lineage classification
    composition: list[DnaCompositionSegment] = []
    lineage = LineageIdentification.unknown_lineage
    primary_match: str | None = None
    primary_pct = 0.0
    method_summary = "no_reference_match"

    if hash_candidates and best_breakdown.get("matched", 0) > 0:
        top = hash_candidates[0]
        primary_match = top.model_id
        primary_pct = top.similarity_pct
        method_summary = "tensor_blake2b"
        comp_total = max(1, best_breakdown["comparable"])
        base_pct = round((best_breakdown["matched"] / comp_total) * 100.0, 1)
        res_pct = round((best_breakdown["residual_diff"] / comp_total) * 100.0, 1)
        head_pct = round((best_breakdown["head_diff"] / comp_total) * 100.0, 1)
        other_pct = round(max(0.0, 100.0 - base_pct - res_pct - head_pct), 1)

        composition.append(
            DnaCompositionSegment(
                label=f"{top.model_id} 由来",
                pct=base_pct,
                tensor_count=best_breakdown["matched"],
                role="base",
                color_hint="#00d4ff",
            )
        )
        if best_breakdown["residual_diff"] > 0:
            composition.append(
                DnaCompositionSegment(
                    label="残差書き戻し層 移植/改変",
                    pct=res_pct,
                    tensor_count=best_breakdown["residual_diff"],
                    role="residual_patch",
                    color_hint="#fb7185",
                )
            )
        if best_breakdown["head_diff"] > 0:
            composition.append(
                DnaCompositionSegment(
                    label="LM Head / 埋め込みパッチ",
                    pct=head_pct,
                    tensor_count=best_breakdown["head_diff"],
                    role="head_patch",
                    color_hint="#fbbf24",
                )
            )
        if best_breakdown["other_diff"] > 0 and other_pct > 0:
            composition.append(
                DnaCompositionSegment(
                    label="その他差分 / 未登録",
                    pct=other_pct,
                    tensor_count=best_breakdown["other_diff"],
                    role="unknown",
                    color_hint="#8b5cf6",
                )
            )

        notes.append(f"DNA鑑定(blake2b): {top.model_id} と {top.similarity_pct}% 一致 ({top.matched_tensors}/{top.total_tensors})")
        if top.matched_tensors == top.total_tensors:
            lineage = LineageIdentification.exact_base_match
        else:
            lineage = LineageIdentification.tensor_transplant_derivative
    elif struct_candidates:
        top = struct_candidates[0]
        primary_match = top.model_id
        primary_pct = top.similarity_pct
        method_summary = "quant_structure"
        composition.append(
            DnaCompositionSegment(
                label=f"{top.model_id} 構造近傍 (推定)",
                pct=primary_pct,
                tensor_count=len(gf.tensors),
                role="base",
                color_hint="#38bdf8",
            )
        )
        rem = round(max(0.0, 100.0 - primary_pct), 1)
        if rem > 0:
            composition.append(
                DnaCompositionSegment(
                    label="未一致・量子化差/独自構造",
                    pct=rem,
                    tensor_count=0,
                    role="unknown",
                    color_hint="#64748b",
                )
            )
        notes.append(f"DNA鑑定(構造類似): 最有力 {top.model_id} ({top.similarity_pct}%) [{top.evidence}]")
        if primary_pct >= 85.0:
            lineage = LineageIdentification.tensor_transplant_derivative
    else:
        notes.append(f"基準DB({len(db.get('models') or {})}件)に近縁候補なし（total_checked={total_checked}）")

    dna_result = DnaLineageResult(
        primary_match=primary_match,
        primary_pct=primary_pct,
        method_summary=method_summary,
        top_candidates=merged,
        composition=composition,
    )
    return lineage, samples[:32], dna_result, notes
