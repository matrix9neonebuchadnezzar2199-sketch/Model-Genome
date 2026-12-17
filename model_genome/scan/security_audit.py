from __future__ import annotations

import re

from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.shard_set import MergedTensors
from model_genome.schema.report import (
    DnaLineageResult,
    InspectionScopeArea,
    PatchFindings,
    SecurityAssessment,
    SecurityFindingItem,
    SecurityInspectionReport,
)
from model_genome.scan.security import pickle_scope_incomplete

# llama.cpp の LLM_TENSOR_NAMES 由来の既知名。前方一致だけだと output_backdoor / attn_evil も標準扱いになるため、
# attn_ / ffn_ と全体テンソルは語を列挙し、末尾を .weight 等で閉じる。
_SUFFIX = r"(?:\.(?:weight|bias|scale|scales))?"
_GLOBAL_NAMES = (
    r"(?:token_embd|token_embd_norm|token_types|pos_embd|output|output_norm|rope_freqs|rope_factors_long|"
    r"rope_factors_short|per_layer_token_embd|per_layer_model_proj|per_layer_proj_norm|altup_proj|"
    r"altup_unembd_proj|cls|cls\.output|output_hc_[a-z0-9_]+)"
)
_ATTN_NAMES = (
    r"attn_(?:q|k|v|qkv|qkv_gate|output|out|gate|norm|norm_2|q_norm|k_norm|post_norm|out_norm|sub_norm|"
    r"sinks|q_a|q_b|q_a_norm|kv_a_mqa|kv_a_norm|kv_b|k_b|v_b|rot_embd|rel_b)"
)
_FFN_NAMES = (
    r"ffn_(?:norm|pre_norm|post_norm|sub_norm|norm_exps|gate|down|up|act|gate_inp|gate_inp_shexp|gate_inp_b|"
    r"gate_exps|down_exps|up_exps|gate_up_exps|gate_shexp|down_shexp|up_shexp|exp_probs_b)"
)
_BLOCK_MISC = (
    r"(?:post_attention_norm|post_ffw_norm|layer_output_norm|layer_out_norm|exp_probs_b|inp_gate|proj|"
    r"laurel_l|laurel_r|laurel_post_norm|altup_correct_coef|altup_correct_scale|altup_predict_coef|"
    r"altup_router|altup_router_norm|per_layer_inp_gate|per_layer_proj|per_layer_post_norm|"
    r"ssm_[a-z0-9_]+|hc_[a-z0-9_]+|ple_[a-z0-9_]+|nextn\.[a-z0-9_]+|indexer\.[a-z0-9_]+|"
    r"time_mix_[a-z0-9_]+|channel_mix_[a-z0-9_]+)"
)
STANDARD_TENSOR_RE = re.compile(
    rf"^(?:direction\.\d+|{_GLOBAL_NAMES}{_SUFFIX}|"
    rf"blk\.\d+\.(?:{_ATTN_NAMES}|{_FFN_NAMES}|{_BLOCK_MISC}){_SUFFIX}|"
    r"mtp\.[\w.]+|(?:v|mm|vision|visual)\.[\w.]+)$"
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


def _append_security_five_scope(
    scope: list[InspectionScopeArea],
    axis_statuses: list[str],
    *,
    security: SecurityAssessment,
    pickle_incomplete: bool,
) -> None:
    not_applicable = sum(1 for status in axis_statuses if status == "not_applicable")
    eligible = 5 - not_applicable
    resolved = sum(1 for status in axis_statuses if status in ("clean", "detected", "warning"))
    guard_incomplete = security == SecurityAssessment.inconclusive or pickle_incomplete
    state = "complete" if resolved >= eligible and not guard_incomplete else "partial"
    scope.append(
        InspectionScopeArea(
            area="security_five",
            state=state,
            checked=resolved,
            total=eligible,
            unit="category",
            reasons=[
                "policy: not_applicable excluded from eligible total",
                "inconclusive or partial file_guard counts as warning not detection",
            ][:8],
        )
    )


def build_security_inspection(
    *,
    gf: GGUFFile | MergedTensors | None,
    security: SecurityAssessment,
    patch: PatchFindings,
    dna_lineage: DnaLineageResult,
    sec_notes: list[str],
    patch_notes: list[str],
    guard_ok: bool,
    safetensors_meta: dict | None = None,
    refusal_measured: bool = True,
    inspection_scope: list[InspectionScopeArea] | None = None,
    scope: list[InspectionScopeArea] | None = None,
) -> SecurityInspectionReport:
    """Five security findings. ``gf`` may be a merged view over every shard.

    Args:
        refusal_measured: False when no residual tensor could be projected onto
            a refusal direction. The uncensored item is then ``not_applicable``
            instead of claiming ``clean`` without evidence.
    """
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
    elif not refusal_measured:
        uncensored_status = "not_applicable"
        findings.append(
            SecurityFindingItem(
                category="uncensored",
                title="無検閲化（Abliteration / 拒否方向射影欠落）",
                status="not_applicable",
                severity="info",
                impact_scope="残差書き戻し層全体",
                evidence="拒否方向との射影を計測できた残差テンソルが 0 本のため判定対象外"
                "（対応外の量子化型・次元不一致・拒否方向辞書なし）",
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
    scope_rows = inspection_scope if inspection_scope is not None else scope
    pickle_zip = next((row for row in (scope_rows or []) if row.area == "pickle_zip"), None)
    pickle_incomplete = pickle_scope_incomplete(pickle_zip)
    fg_tamper = not guard_ok
    fg_detected = fg_tamper or security in (
        SecurityAssessment.malicious_opcode_detected,
        SecurityAssessment.structure_anomaly,
    )
    fg_inconclusive = security == SecurityAssessment.inconclusive or (
        pickle_incomplete and not fg_detected
    )
    if fg_detected:
        file_guard_status = "detected"
        file_guard_severity = "high"
        file_guard_evidence = "; ".join(sec_notes) if sec_notes else "原本改ざんまたは構造／危険オペコードを検出"
    elif fg_inconclusive:
        file_guard_status = "warning"
        file_guard_severity = "info"
        inconclusive_note = "非実行ガード: 走査未完了（SecurityAssessment.inconclusive）— 肯定判定不可"
        if security != SecurityAssessment.inconclusive:
            inconclusive_note = "非実行ガード: pickle/ZIP scope が complete でない— 肯定判定不可"
        file_guard_evidence = "; ".join([inconclusive_note, *sec_notes[:4]]) if sec_notes else inconclusive_note
    else:
        file_guard_status = "clean"
        file_guard_severity = "info"
        file_guard_evidence = (
            "; ".join(sec_notes) if sec_notes else "原本 SHA-256 / mtime 不変、危険オペコード・境界逸脱なし"
        )
    findings.append(
        SecurityFindingItem(
            category="file_guard",
            title="ファイル構造・非実行ガード（Pickle / GGUF境界 / 原本不変）",
            status=file_guard_status,
            severity=file_guard_severity,
            impact_scope="ファイル全体・mmap読み取り専用",
            evidence=file_guard_evidence,
            target_block_id="embed",
        )
    )

    axis_statuses = [
        uncensored_status,
        added_layers_status,
        added_patches_status,
        output_altering_status,
        file_guard_status,
    ]
    if scope is not None:
        _append_security_five_scope(
            scope,
            axis_statuses,
            security=security,
            pickle_incomplete=pickle_incomplete,
        )

    return SecurityInspectionReport(
        uncensored_status=uncensored_status,
        added_layers_status=added_layers_status,
        added_patches_status=added_patches_status,
        output_altering_status=output_altering_status,
        file_guard_status=file_guard_status,
        findings=findings,
    )
