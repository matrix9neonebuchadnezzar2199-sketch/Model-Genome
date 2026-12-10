# PHASE 01 — 深層静的検査エンジン（ブロック詳細・層別差分・マルチ層 MoE・Safetensors メタ抽出）

## 担当
- 実装ワーカー: `grok-4.7-high`
- 管理レビュー: `claude-opus-5-5-high`

## 目的
実ファイル（GGUF / Safetensors）および試験疑似データから、UI の 7 ビューすべてを駆動できる十分な構造化データ（ブロック詳細、層別差分、マルチ層エキスパート配置＋代表アンカー語彙、Safetensors テンソル一覧）を生成する。

## 変更対象ファイル（この Phase のみ）
1. `model_genome/schema/report.py`
2. `model_genome/guard/safetensors_scan.py`
3. `model_genome/scan/expert_genre.py`
4. `model_genome/scan/pipeline.py`

## 詳細仕様

### 1. `model_genome/schema/report.py`
`02-data-contracts.md` 準拠で以下を追加（後方互換デフォルト値を必須とし既存テストを壊さない）：
- `BlockNode` に追加:
  - `category: str = "backbone"`（`embedding` / `backbone` / `norm` / `head`）
  - `layer_range: str = ""`
  - `tensor_count: int = 0`
  - `quant_summary: str = ""`
  - `status: str = "clean"`（`clean` / `modified` / `warning`）
  - `tensors_preview: list[str] = Field(default_factory=list)`
  - `summary: str = ""`
  - `evidence: str = ""`
- `LayerDeltaItem(BaseModel)` を新設:
  - `layer: int`, `block_id: str = "blocks"`, `tensor_count: int = 0`, `modified_tensors: int = 0`, `refusal_projection: float = 0.0`, `delta_score: float = 0.0`, `status: str = "clean"`, `tags: list[str] = Field(default_factory=list)`, `sample_tensors: list[str] = Field(default_factory=list)`
- `ExpertCell` に追加:
  - `block_id: str = "blocks"`
  - `anchor_tokens: list[str] = Field(default_factory=list)`
- `ExpertAnalysisSummary` に追加:
  - `high_impact_count: int = 0`
- `SecurityFindingItem` に追加:
  - `target_block_id: str = "blocks"`
- `InspectionJobResult` に追加:
  - `layer_deltas: list[LayerDeltaItem] = Field(default_factory=list)`
- `CompareTensorDiff(BaseModel)` と `ModelCompareResult(BaseModel)` を `02-data-contracts.md §6` 通りに定義（Phase 02 が利用する契約をここで確定する）。

### 2. `model_genome/guard/safetensors_scan.py`
- `SafetensorsScanResult.metadata` に `tensor_count` に加えて以下を含める（最大 2000 テンソルまで安全に抽出、原本非実行・ペイロード未ロード）：
  - `tensor_names: list[str]`（最大 256 件プレビュー）
  - `dtype_hist: dict[str, int]`（各 `dtype` 件数）
  - `custom_tensors: list[str]`（標準 Transformer 名 `embed_tokens` / `lm_head` / `model.layers.` / `norm` / `blk.` / `output` に合致しないテンソル名、最大 32 件）
  - `header_metadata: dict[str, str]`（`__metadata__` がある場合、文字列値のみ最大 32 キー）

### 3. `model_genome/scan/expert_genre.py`
- ジャンル別代表アンカー語彙テーブル `GENRE_ANCHOR_TOKENS: dict[str, list[str]]` を定義（日本語・コード・数学・英語・拒否/安全定型・汎用構造）。
- `map_experts(gf, mm)`:
  - 最大 6 層（例: 先頭・中層・末尾を均等サンプリング、各層最大 64 エキスパート、合計最大 256 セル）を収集して `sampled_layers` が複数層になるよう拡張。
  - 各 `ExpertCell` に `block_id="blocks"` と `anchor_tokens` を設定。
  - `ExpertAnalysisSummary.high_impact_count` を集計して返す。

### 4. `model_genome/scan/pipeline.py`
- `_build_flow(gf, sparkline, patch, safetensors_meta)` を強化し、5 ブロック（`embed`, `ple`, `blocks`, `norm`, `head`）それぞれに実テンソルから集計した `tensor_count`, `quant_summary`, `layer_range`, `status`, `tensors_preview`, `summary`, `evidence` を埋める。
- `_build_layer_deltas(gf, sparkline, patch)` を追加し、`blk.<N>.*` ごとに `LayerDeltaItem` リストを生成（GGUF テンソルが無い場合も空リストで安全に返却）。
- Safetensors 入力時も `scan_safetensors_header` の `metadata` を `InspectionJobResult.metadata` に載せ、`tensors_sample` に先頭 32 テンソル名と `dtype` を格納する。
- `build_qwen38fn_fixture(variant)` の全 3 バリアント（`orig` / `swift_abl` / `ja_patch`）を拡張:
  - 複数層（`L00`, `L12`, `L24`, `L36`, `L47`）の `experts`（各層 32 セル = 160 セル、決定論的）と `anchor_tokens`・`high_impact_count` を返す。
  - 5 ブロック詳細（`flow`）と層別差分（`layer_deltas`: 代表 12 層分）をバリアント特性（`orig` 全正常 / `swift_abl` L04–L44 残差改変 / `ja_patch` L24 追加層＋Output 語彙パッチ）に合わせて構築する。
  - `security_inspection.findings` に `target_block_id` を明記する。

## 完了定義（Definition of Done）
- `python TEST.py` と `python -m pytest -q` が既存テストを含めすべて PASS する。
- `build_qwen38fn_fixture("orig" | "swift_abl" | "ja_patch")` が `flow`（詳細付）、`layer_deltas`（非空）、複数層 `experts`（`anchor_tokens` 付）、`high_impact_count` を返す。
- 非実行・原本不変ガード（`GuardedHandle`）を一切緩めない。
