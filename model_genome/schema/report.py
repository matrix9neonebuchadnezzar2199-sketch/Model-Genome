from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    completed = "completed"
    partial_limit_reached = "partial_limit_reached"
    failed = "failed"


class Coverage(str, Enum):
    full_tensors = "full_tensors"
    header_and_sampled_layers = "header_and_sampled_layers"
    header_only = "header_only"
    unsupported_format = "unsupported_format"
    partial = "partial"


class SecurityAssessment(str, Enum):
    malicious_opcode_detected = "malicious_opcode_detected"
    template_anomaly = "template_anomaly"
    structure_anomaly = "structure_anomaly"
    no_known_indicators = "no_known_indicators"
    inconclusive = "inconclusive"


class LineageIdentification(str, Enum):
    exact_base_match = "exact_base_match"
    tensor_transplant_derivative = "tensor_transplant_derivative"
    theta_cluster_match = "theta_cluster_match"
    unknown_lineage = "unknown_lineage"


class PatchFindings(str, Enum):
    abliteration_signature = "abliteration_signature"
    ja_vocab_patch = "ja_vocab_patch"
    lora_baked_head = "lora_baked_head"
    unknown_tensor_delta = "unknown_tensor_delta"
    none_observed = "none_observed"


class Capability(str, Enum):
    tier1_and_theta = "tier1_and_theta"
    tier1_gguf_only = "tier1_gguf_only"
    pickle_guard_only = "pickle_guard_only"


class FiveAxisReport(BaseModel):
    coverage: Coverage
    security_assessment: SecurityAssessment
    lineage_identification: LineageIdentification
    patch_findings: PatchFindings
    capability: Capability


class DnaCandidate(BaseModel):
    model_id: str
    repo: str = ""
    similarity_pct: float = Field(..., ge=0.0, le=100.0)
    method: str  # tensor_blake2b | quant_structure | theta_cosine
    matched_tensors: int = 0
    total_tensors: int = 0
    evidence: str = ""


class DnaCompositionSegment(BaseModel):
    label: str
    pct: float = Field(..., ge=0.0, le=100.0)
    tensor_count: int = 0
    role: str = "base"  # base | residual_patch | head_patch | unknown
    color_hint: str = "#00d4ff"


class DnaLineageResult(BaseModel):
    primary_match: str | None = None
    primary_pct: float = 0.0
    method_summary: str = "no_reference_match"
    top_candidates: list[DnaCandidate] = Field(default_factory=list)
    composition: list[DnaCompositionSegment] = Field(default_factory=list)


class BlockNode(BaseModel):
    id: str
    label: str
    badges: list[str] = Field(default_factory=list)
    sparkline: list[float] = Field(default_factory=list)
    # 02-data-contracts §2。既存の id/label だけの構築を壊さないよう全てデフォルト付き。
    category: str = "backbone"  # embedding | backbone | norm | head
    layer_range: str = ""
    tensor_count: int = 0
    quant_summary: str = ""
    status: str = "clean"  # clean | modified | warning
    tensors_preview: list[str] = Field(default_factory=list)
    summary: str = ""
    evidence: str = ""


class LayerDeltaItem(BaseModel):
    layer: int
    block_id: str = "blocks"
    tensor_count: int = 0
    modified_tensors: int = 0
    # None = 未計測。0.0 は「拒否方向が消えた」という計測結果なので欠測に使わない。
    refusal_projection: float | None = None
    delta_score: float = 0.0
    status: str = "clean"  # clean | modified | warning
    tags: list[str] = Field(default_factory=list)
    sample_tensors: list[str] = Field(default_factory=list)


class ExpertCell(BaseModel):
    layer: int
    expert_index: int
    genre: str
    confidence: float
    modified: bool = False
    quant_type: str = "Q8_0"
    router_norm: float = 0.0
    genre_scores: dict[str, float] = Field(default_factory=dict)
    shared_overlap: float = 0.0
    blake2b_status: str = "unverified"  # matched | modified | unverified
    output_impact: str = "low"  # high | medium | low
    block_id: str = "blocks"
    anchor_tokens: list[str] = Field(default_factory=list)


class ExpertAnalysisSummary(BaseModel):
    total_experts: int = 0
    modified_count: int = 0
    sampled_layers: list[int] = Field(default_factory=list)
    router_entropy: float = 0.0
    genre_distribution: dict[str, int] = Field(default_factory=dict)
    high_impact_count: int = 0
    affinity_method: str = "vocab_embedding"
    note: str = "静的語彙親和性による推定（実推論発火率ではありません）"


class SecurityFindingItem(BaseModel):
    category: str  # uncensored | added_layer | added_patch | output_altering | file_guard
    title: str
    status: str  # detected | warning | clean | not_applicable
    severity: str  # high | medium | low | info
    impact_scope: str = ""
    affected_layers: list[str] = Field(default_factory=list)
    affected_tensors: list[str] = Field(default_factory=list)
    evidence: str = ""
    target_block_id: str = "blocks"  # embed | ple | blocks | norm | head


class SupplyChainCheckId(str, Enum):
    metadata = "metadata"
    jinja = "jinja"
    hidden = "hidden"
    system = "system"
    download_exec = "download_exec"
    forced_tool = "forced_tool"
    agent = "agent"
    modelfile = "modelfile"
    baseline = "baseline"


class SupplyChainStatus(str, Enum):
    clear = "clear"
    flagged = "flagged"
    partial = "partial"
    unavailable = "unavailable"
    error = "error"
    not_applicable = "not_applicable"
    changed = "changed"
    match = "match"


class SupplyChainCheck(BaseModel):
    id: SupplyChainCheckId
    status: SupplyChainStatus
    evidence: list[str] = Field(default_factory=list, max_length=8)


class SecurityInspectionReport(BaseModel):
    uncensored_status: str = "clean"
    added_layers_status: str = "clean"
    added_patches_status: str = "clean"
    output_altering_status: str = "clean"
    file_guard_status: str = "clean"
    findings: list[SecurityFindingItem] = Field(default_factory=list)


class ThetaPanel(BaseModel):
    status: str
    reason: str | None = None
    neighbors: list[dict[str, Any]] = Field(default_factory=list)
    latent_dim: int = 128
    sampling: dict[str, Any] = Field(default_factory=dict)


class InspectionScopeArea(BaseModel):
    area: str
    state: Literal["complete", "partial", "not_checked", "not_applicable"]
    checked: int = Field(default=0, ge=0)
    total: int | None = Field(default=None, ge=0)
    unit: str = ""
    reasons: list[str] = Field(default_factory=list)


class WeightComparison(BaseModel):
    state: str = "not_checked"
    sampled_tensors: int = 0
    eligible_tensors: int = 0
    mean_cosine: float | None = None
    cross_quantization: bool = False
    reasons: list[str] = Field(default_factory=list)


class ShardInfo(BaseModel):
    paths: list[str] = Field(default_factory=list)
    combined_bytes: int = 0
    split_count: int = 1


class AsyncJobStatus(BaseModel):
    job_id: str
    kind: str = ""
    # queued | running | cancelling | completed | cancelled | failed
    # cancelling はキャンセル要求後、ワーカースレッドが抜けるまで。同時実行枠を占有し続ける。
    status: str = "queued"
    progress_pct: float = 0.0
    bytes_processed: int = 0
    current_label: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    target_paths: list[str] = Field(default_factory=list)


class InspectionJobResult(BaseModel):
    job_id: str
    job: dict[str, str]
    axes: FiveAxisReport
    analysis_stage: str = "stage1_sampled"
    can_deep_verify: bool = True
    shard_info: ShardInfo = Field(default_factory=ShardInfo)
    dna_lineage: DnaLineageResult = Field(default_factory=DnaLineageResult)
    metadata: dict[str, Any] = Field(default_factory=dict)
    tensors_sample: list[dict[str, Any]] = Field(default_factory=list)
    flow: list[BlockNode] = Field(default_factory=list)
    layer_deltas: list[LayerDeltaItem] = Field(default_factory=list)
    experts: list[ExpertCell] = Field(default_factory=list)
    expert_summary: ExpertAnalysisSummary = Field(default_factory=ExpertAnalysisSummary)
    security_inspection: SecurityInspectionReport = Field(default_factory=SecurityInspectionReport)
    theta: ThetaPanel | None = None
    file_guard: dict[str, Any] = Field(default_factory=dict)
    supply_chain: list[SupplyChainCheck] = Field(default_factory=list)
    inspection_scope: list[InspectionScopeArea] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DiagnoseReport(BaseModel):
    gates: dict[str, dict[str, Any]]
    version: str


class CompareTensorDiff(BaseModel):
    """One tensor that differs between two static inspections.

    Phase 02 fills this. Defaults keep the contract constructable before then.
    """

    name: str = ""
    hash_a: str = ""
    hash_b: str = ""
    type_a: str = ""
    type_b: str = ""
    role: str = "other"  # residual_patch | head_patch | other


class ModelCompareResult(BaseModel):
    """Static A/B tensor diff. Defined here so Phase 02 can return it unchanged."""

    analysis_stage: str = "stage1_sampled"
    can_deep_verify: bool = True
    path_a: str = ""
    path_b: str = ""
    format_a: str = ""
    format_b: str = ""
    total_tensors_a: int = 0
    total_tensors_b: int = 0
    common_tensors: int = 0
    identical_tensors: int = 0
    modified_tensors: int = 0
    similarity_pct: float = 0.0
    added_in_b: list[str] = Field(default_factory=list)
    removed_in_b: list[str] = Field(default_factory=list)
    output_altering_changes: list[str] = Field(default_factory=list)
    layer_diffs: list[LayerDeltaItem] = Field(default_factory=list)
    modified_sample: list[CompareTensorDiff] = Field(default_factory=list)
    supply_chain: list[SupplyChainCheck] = Field(default_factory=list)
    weight_comparison: WeightComparison = Field(default_factory=WeightComparison)
    notes: list[str] = Field(default_factory=list)
