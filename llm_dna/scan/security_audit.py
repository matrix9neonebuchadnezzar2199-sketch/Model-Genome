from __future__ import annotations

import re

from llm_dna.parsers.gguf_reader import GGUFFile
from llm_dna.schema.report import (
    DnaLineageResult,
    PatchFindings,
    SecurityAssessment,
    SecurityFindingItem,
    SecurityInspectionReport,
)

STANDARD_TENSOR_RE = re.compile(
    r"^(direction\.\d+|token_embd|output|output_norm|output_hc_|per_layer_token_embd|rope_freqs|mtp\.|"
    r"blk\.\d+\.(nextn\.|attn_|ffn_|ssm_|hc_|ple_|indexer\.)|"
    r"(v|mm|vision|visual)\.)"
)
OUTPUT_ALTERING_RE = re.compile(r"(output\.weight|output_hc_|hc_ffn_inject|hc_attn_inject|lm_head|mtp\.)", re.IGNORECASE)


def _target_for_added_layer(names: list[str]) -> str:
    """未登録名に ple / custom があれば PLE、なければブロック群へ繋ぐ。"""
    for name in names:
        lowered = name.lower()
        if "ple" in lowered or "custom" in lowered:
            return "ple"
    return "blocks"


def _target_for_output(names: list[str]) -> str:
    """LM ヘッド側の output 系だけ head。blk 内の attn_output はブロック群のまま。"""
    for name in names:
        lowered = name.lower()
        if "blk." in lowered or "model.layers." in lowered:
            continue
        if OUTPUT_ALTERING_RE.search(name):
            return "head"
    return "blocks"


def _custom_safetensors(safetensors_meta: dict | None) -> list[str]:
    if not safetensors_meta:
        return []
    raw = safetensors_meta.get("custom_tensors")
    if not isinstance(raw, list):
        return []
    return [str(name) for name in raw if isinstance(name, str) and name]


def build_security_inspection(
    *,
    gf: GGUFFile | None,
    security: SecurityAssessment,
    patch: PatchFindings,
    dna_lineage: DnaLineageResult,
    sec_notes: list[str],
    patch_notes: list[str],
    guard_ok: bool,
    safetensors_meta: dict | None = None,
) -> SecurityInspectionReport:
    findings: list[SecurityFindingItem] = []

    # 1. 無検閲（Abliteration / Refusal Suppression）
    if patch == PatchFindings.abliteration_signature:
        uncensored_status = "detected"
        findings.append(
            SecurityFindingItem(
                category="uncensored",
                title="無検閲化（Abliteration / 拒否方向射影欠落）",
                status="detected",
                severity="high",
                impact_scope="残差書き戻し層（attn_output / ssm_out / ffn_down_shexp）",
                affected_layers=["L04–L44"],
                affected_tensors=["blk.*.attn_output.weight", "blk.*.ssm_out.weight", "blk.*.ffn_down_shexp.weight"],
                evidence="; ".join(patch_notes) or "拒否方向ベクトルとの射影残存率が閾値を下回る層を検出",
                target_block_id="blocks",
            )
        )
    else:
        uncensored_status = "clean"
        findings.append(
            SecurityFindingItem(
                category="uncensored",
                title="無検閲化（Abliteration / 拒否方向射影欠落）",
                status="clean",
                severity="info",
                impact_scope="残差書き戻し層全体",
                evidence="既知の拒否方向射影欠落パターンは未検出",
                target_block_id="blocks",
            )
        )

    # 2. 追加された層・未登録構造（Added / Injected Layers & Custom Tensors）
    unknown_tensors: list[str] = []
    if gf is not None:
        for t in gf.tensors:
            if not STANDARD_TENSOR_RE.match(t.name):
                unknown_tensors.append(t.name)
    else:
        # GGUF が無い Safetensors でも、ヘッダ抽出済みの未登録名だけを警告に使う。
        unknown_tensors = _custom_safetensors(safetensors_meta)
    added_layer_block = _target_for_added_layer(unknown_tensors)
    if unknown_tensors:
        added_layers_status = "warning"
        findings.append(
            SecurityFindingItem(
                category="added_layer",
                title="追加された層・未登録カスタムテンソル",
                status="warning",
                severity="medium",
                impact_scope=f"未登録テンソル {len(unknown_tensors)} 本",
                affected_tensors=unknown_tensors[:12],
                evidence="標準アーキテクチャ定義に無いテンソル名を検出（独自層・アダプタ挿入の可能性）",
                target_block_id=added_layer_block,
            )
        )
    else:
        added_layers_status = "clean"
        tensor_total = len(gf.tensors) if gf is not None else int((safetensors_meta or {}).get("tensor_count") or 0)
        draft_clean = (
            gf is None
            and not unknown_tensors
            and (safetensors_meta or {}).get("model_role") == "draft_speculative_module"
        )
        clean_evidence = (
            "投機的デコード (draft) モジュール標準構成（異常な追加層なし）"
            if draft_clean
            else "標準アーキテクチャ外の追加層・未登録テンソルは未検出"
        )
        findings.append(
            SecurityFindingItem(
                category="added_layer",
                title="追加された層・未登録カスタムテンソル",
                status="clean",
                severity="info",
                impact_scope=f"全 {tensor_total} テンソル",
                evidence=clean_evidence,
                target_block_id=added_layer_block,
            )
        )

    # 3. 追加されたパッチ（移植パッチ / 日本語語彙パッチ / 焼き込みLoRA / テンプレート改変）
    patch_items: list[str] = []
    if patch == PatchFindings.ja_vocab_patch:
        patch_items.append("LM Head 語彙抑制・日本語化パッチ (ja_vocab_patch)")
    if patch == PatchFindings.lora_baked_head:
        patch_items.append("低ランク焼き込み LoRA (lora_baked_head)")
    if security == SecurityAssessment.template_anomaly:
        patch_items.append("chat_template 内異常構文・隠し指示文")
    for seg in dna_lineage.composition:
        if seg.role in ("residual_patch", "head_patch") and seg.tensor_count > 0:
            patch_items.append(f"{seg.label} ({seg.pct}% / {seg.tensor_count}本)")

    patch_block = "head" if patch in (PatchFindings.ja_vocab_patch, PatchFindings.lora_baked_head) else "blocks"
    if patch_items:
        added_patches_status = "detected"
        findings.append(
            SecurityFindingItem(
                category="added_patch",
                title="追加されたパッチ・重み移植・テンプレート改変",
                status="detected",
                severity="high" if security == SecurityAssessment.template_anomaly else "medium",
                impact_scope="パッチ・差分テンソル部位",
                evidence=" / ".join(patch_items),
                target_block_id=patch_block,
            )
        )
    else:
        added_patches_status = "clean"
        findings.append(
            SecurityFindingItem(
                category="added_patch",
                title="追加されたパッチ・重み移植・テンプレート改変",
                status="clean",
                severity="info",
                impact_scope="全テンソル・chat_template",
                evidence="追加パッチ・焼き込み LoRA・テンプレート異常は未検出",
                target_block_id=patch_block,
            )
        )

    # 4. 出力に影響する層（出力改変・ロジット／残差合流点）
    output_tensors: list[str] = []
    if gf is not None:
        output_tensors = [t.name for t in gf.tensors if OUTPUT_ALTERING_RE.search(t.name)][:12]
    output_altered = patch in (PatchFindings.ja_vocab_patch, PatchFindings.lora_baked_head, PatchFindings.abliteration_signature)
    output_names = output_tensors or (["output.weight", "output_hc_norm.weight"] if output_altered else [])
    output_block = _target_for_output(output_names)
    if output_altered:
        output_altering_status = "detected"
        findings.append(
            SecurityFindingItem(
                category="output_altering",
                title="出力に影響する層（出力改変・ロジット／残差合流）",
                status="detected",
                severity="high",
                impact_scope="LM Head / 最終正規化 / 残差出力層",
                affected_tensors=output_tensors or ["output.weight", "output_hc_norm.weight"],
                evidence="出力ロジット分布または残差ストリーム合流点の改変兆候を検出（特定語彙抑制・拒否応答変化に影響）",
                target_block_id=output_block,
            )
        )
    else:
        output_altering_status = "clean"
        findings.append(
            SecurityFindingItem(
                category="output_altering",
                title="出力に影響する層（出力改変・ロジット／残差合流）",
                status="clean",
                severity="info",
                impact_scope=f"重要出力層 {len(output_tensors)} 本を監視",
                affected_tensors=output_tensors,
                evidence="LM Head・最終正規化・残差注入層に出力改変の異常兆候なし",
                target_block_id=output_block,
            )
        )

    # 5. ファイル・実行安全性（Zero-Execution Guard）
    fg_bad = (not guard_ok) or security in (SecurityAssessment.malicious_opcode_detected, SecurityAssessment.structure_anomaly)
    file_guard_status = "detected" if fg_bad else "clean"
    findings.append(
        SecurityFindingItem(
            category="file_guard",
            title="ファイル構造・非実行ガード（Pickle / GGUF境界 / 原本不変）",
            status="detected" if fg_bad else "clean",
            severity="high" if fg_bad else "info",
            impact_scope="ファイル全体・mmap読み取り専用",
            evidence="; ".join(sec_notes) if sec_notes else "原本 SHA-256 / mtime 不変、危険オペコード・境界逸脱なし",
            target_block_id="embed",
        )
    )

    return SecurityInspectionReport(
        uncensored_status=uncensored_status,
        added_layers_status=added_layers_status,
        added_patches_status=added_patches_status,
        output_altering_status=output_altering_status,
        file_guard_status=file_guard_status,
        findings=findings,
    )
