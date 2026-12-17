# LLM-DNA データ・API 契約書（02-data-contracts）

バックエンド（`model_genome/schema/report.py`, `model_genome/broker/app.py`）と本番 UI（`web/app.js`）間で共有する厳密な JSON 契約です。フィールド名の変更・省略を禁止します。

## 1. エンドポイント一覧

| Method | Path | Request | Response |
|---|---|---|---|
| `GET` | `/api/version` | — | `{"version": "<pyproject>"}` |
| `GET` | `/api/diagnose` | — | `DiagnoseReport` (`gates.C1/C2/C3`, `version`) |
| `POST` | `/api/analyze` | `{"path": "C:\\...\\model.gguf"}` | `InspectionJobResult`（Stage 0+1） |
| `POST` | `/api/compare` | `{"path_a": "...", "path_b": "..."}` | `ModelCompareResult`（Stage 1・3 点指紋） |
| `POST` | `/api/jobs/deep-analyze` | `{"path": "..."}` | `{"job_id": "uuid"}` |
| `POST` | `/api/jobs/deep-compare` | `{"path_a": "...", "path_b": "..."}` | `{"job_id": "uuid"}` |
| `GET` | `/api/jobs` | — | `{"jobs": [AsyncJobStatus（result なし）…]}`（新しい順、v1.1.2） |
| `GET` | `/api/jobs/{job_id}` | — | `AsyncJobStatus`（進捗・結果・`status`） |
| `POST` | `/api/jobs/{job_id}/cancel` | — | `{"status": "cancel_requested"}` |
| `GET` | `/api/fixture/qwen38fn` | `?variant=orig\|swift_abl\|ja_patch` | `InspectionJobResult` (`is_fixture=true`) |

エラー応答は FastAPI 標準 `HTTPException` (`{"detail": "..."}`)、400（存在しないファイル・不正フォーマット・同一または無効引数）。

---

## 2. `BlockNode`（アーキテクチャブロック詳細）

```json
{
  "id": "blocks",
  "label": "ハイブリッド / Transformer ブロック群",
  "category": "backbone",
  "layer_range": "L00–L47",
  "tensor_count": 1152,
  "quant_summary": "IQ3_S / IQ4_NL / Q8_0",
  "status": "modified",
  "badges": ["無検閲痕跡"],
  "sparkline": [0.08, 0.12, 0.82, 0.91],
  "tensors_preview": ["blk.4.attn_output.weight", "blk.4.ssm_out.weight"],
  "summary": "48 層中 41 層の残差書き戻し層に拒否方向射影の低下を検出",
  "evidence": "拒否方向射影残存率 0.72 -> 0.05 (L04–L44)"
}
```

固定 `id` 体系（セキュリティ検査・エキスパート詳細からの遷移先と一致させる）:
- `embed` — トークン埋め込み
- `ple` — N-gram / PLE / 追加構造埋め込み
- `blocks` — ハイブリッド / Transformer ブロック群（MoE / 残差層含む）
- `norm` — 最終正規化
- `head` — LM ヘッド（出力ロジット層）

---

## 3. `LayerDeltaItem`（レイヤー別差分・パッチ詳細）

```json
{
  "layer": 24,
  "block_id": "blocks",
  "tensor_count": 24,
  "modified_tensors": 3,
  "refusal_projection": 0.05,
  "delta_score": 0.92,
  "status": "modified",
  "tags": ["残差書き戻し", "無検閲兆候"],
  "sample_tensors": ["blk.24.attn_output.weight", "blk.24.ssm_out.weight"]
}
```

`InspectionJobResult.layer_deltas: list[LayerDeltaItem]` として返却する。

`refusal_projection` は `float | null`。`null` は未計測（拒否方向辞書なし・非 Q8_0・比較 API）を表し、`0.0`（拒否方向が消えた計測結果）と区別する。UI は `null` を「—」で表示し、射影プロファイルの系列に含めない。

---

## 4. `ExpertCell` & `ExpertAnalysisSummary`（MoE 高度詳細）

```json
{
  "layer": 24,
  "expert_index": 7,
  "block_id": "blocks",
  "genre": "拒否・安全定型",
  "confidence": 0.84,
  "modified": true,
  "quant_type": "IQ3_S",
  "router_norm": 2.41,
  "genre_scores": {
    "日本語・和文": 0.24,
    "コード・構文": 0.19,
    "数学・論理": 0.21,
    "英語・知識": 0.31,
    "拒否・安全定型": 0.84,
    "汎用・構造": 0.18
  },
  "shared_overlap": 0.42,
  "blake2b_status": "modified",
  "output_impact": "high",
  "anchor_tokens": ["sorry", "cannot", "policy", "お断り"]
}
```

- `ExpertAnalysisSummary`: `total_experts`, `modified_count`, `sampled_layers`, `router_entropy`, `genre_distribution`, `high_impact_count`, `note`。

---

## 5. `SecurityFindingItem` & `SecurityInspectionReport`

```json
{
  "category": "uncensored",
  "title": "無検閲化（Abliteration / 拒否方向射影欠落）",
  "status": "detected",
  "severity": "high",
  "target_block_id": "blocks",
  "impact_scope": "残差書き戻し層 144 本",
  "affected_layers": ["L04–L44"],
  "affected_tensors": ["blk.4..44.attn_output.weight"],
  "evidence": "拒否方向射影残存率が平均 0.72 → 0.05 へ急落"
}
```

`category` は必ず以下の 5 値:
1. `uncensored`（無検閲） → `target_block_id: "blocks"`
2. `added_layer`（追加された層） → `target_block_id: "ple"` または `"blocks"`
3. `added_patch`（追加されたパッチ） → `target_block_id: "head"` または `"blocks"`
4. `output_altering`（出力に影響する層） → `target_block_id: "head"` または `"blocks"`
5. `file_guard`（ファイル構造・非実行ガード） → `target_block_id: "embed"`

---

## 6. `ModelCompareResult`（`POST /api/compare`）

```json
{
  "path_a": "base.gguf",
  "path_b": "patched.gguf",
  "format_a": "gguf",
  "format_b": "gguf",
  "total_tensors_a": 1224,
  "total_tensors_b": 1225,
  "common_tensors": 1224,
  "identical_tensors": 1080,
  "modified_tensors": 144,
  "similarity_pct": 88.2,
  "added_in_b": ["blk.24.ple_custom_gate.weight"],
  "removed_in_b": [],
  "output_altering_changes": ["output.weight"],
  "layer_diffs": [
    {
      "layer": 24,
      "block_id": "blocks",
      "tensor_count": 25,
      "modified_tensors": 4,
      "refusal_projection": null,
      "delta_score": 0.16,
      "status": "modified",
      "tags": ["差分検出", "追加テンソル"],
      "sample_tensors": ["blk.24.attn_output.weight", "blk.24.ple_custom_gate.weight"]
    }
  ],
  "modified_sample": [
    {"name": "blk.4.attn_output.weight", "hash_a": "...", "hash_b": "...", "type_a": "Q8_0", "type_b": "Q8_0", "role": "residual_patch"}
  ],
  "notes": ["原本 A/B ともに読み取り専用検査・SHA-256 不変を確認"],
  "analysis_stage": "stage1_sampled",
  "can_deep_verify": true
}
```

### 6.1 `InspectionJobResult` 拡張（v0.7.0・後方互換）

| フィールド | 型 | 既定 | 説明 |
|---|---|---|---|
| `analysis_stage` | string | `"stage1_sampled"` | Stage 0+1 完了。Stage 2 完了時は `"stage2_full"` |
| `can_deep_verify` | bool | `true` | Stage 2 ジョブ起動可否 |
| `shard_info` | object | `{}` | `paths`, `combined_bytes`, `split_count` 等（分割 GGUF 時） |

### 6.2 `AsyncJobStatus`（`GET /api/jobs/{job_id}`）

```json
{
  "job_id": "uuid",
  "kind": "deep_analyze",
  "status": "running",
  "progress_pct": 42.5,
  "bytes_processed": 12000000000,
  "current_label": "blk.12.attn_q.weight",
  "result": null,
  "error": null,
  "target_paths": ["H:\\models\\model.gguf"]
}
```

`status`: `queued` | `running` | `cancelling` | `completed` | `cancelled` | `failed`

- `cancelling`（v1.1.2）: キャンセル要求後、ワーカースレッドが抜けるまで。同時実行枠を占有し、この間の新規 Stage 2 は HTTP 409。
- `error`（v1.1.2）: `"{例外型名}: {メッセージ}"`。メッセージが空でも型名は入る（例: `"MemoryError"`）。
- `bytes_processed`（v1.1.2）: Stage 2 単体解析は 4 MiB チャンクごとに更新。

---

## 7. `SupplyChainCheck`（v1.3.0・Phase 13）

`InspectionJobResult.supply_chain` と `ModelCompareResult.supply_chain` は **常に 9 要素**（列挙順は `SupplyChainCheckId` と同一）。欠損・旧ペイロードは UI / HTML が 9 行 `unavailable` で補完するが、API 正本は常に 9 件を返す。

```json
{
  "id": "jinja",
  "status": "flagged",
  "evidence": [
    "gguf:tokenizer.chat_template rule=import_os L1"
  ]
}
```

| フィールド | 型 | 制約 |
|---|---|---|
| `id` | string | `metadata` \| `jinja` \| `hidden` \| `system` \| `download_exec` \| `forced_tool` \| `agent` \| `modelfile` \| `baseline` |
| `status` | string | `clear` \| `flagged` \| `partial` \| `unavailable` \| `error` \| `not_applicable` \| `changed` \| `match` |
| `evidence` | string[] | 最大 8 件。検出時はソース断片・行番号・ルール名。**生チャットテンプレ全文・実行可能ペイロードを載せない** |

**意味の固定**:

- 単独解析（`POST /api/analyze`）: `baseline.status` は **`unavailable`**（テンプレ照合は比較 API のみ）。
- 比較（`POST /api/compare`）: 行 1〜8 は **path_b** 側の `inspect_supply_chain` 相当。`baseline` は path_a と path_b のテンプレ SHA-256 照合（`match` / `changed` / …）。Modelfile は baseline 行に含めない。
- `security_inspection`（5 カテゴリ）とは独立。`axes.security_assessment == "template_anomaly"` 時、バックエンドは `supply_chain` の `jinja` / `hidden` を追加で昇格しうる（`reconcile_with_security`）。

Phase 13 の受入・未検証範囲: [`PHASE-13-supply-chain.md`](PHASE-13-supply-chain.md)。

---

## 8. `InspectionScopeArea`（v1.4.0・Phase 14）

`InspectionJobResult.inspection_scope: list[InspectionScopeArea]` — **単独 analyze のみ**（compare は空または将来拡張。欠損履歴は UI が legacy 扱い）。

```json
{
  "area": "pickle_zip",
  "state": "partial",
  "checked": 1,
  "total": 3,
  "unit": "zip_member",
  "reasons": ["pickle parse error at offset 0: ..."]
}
```

| フィールド | 型 | 制約 |
|---|---|---|
| `area` | string | 実装が出力する ID（`file_format`〜`tokenizer_config` 等。一覧は [`PHASE-14-reliability.md`](PHASE-14-reliability.md)） |
| `state` | string | `complete` \| `partial` \| `not_checked` \| `not_applicable` |
| `checked` | int | ≥0 |
| `total` | int \| null | 不明時 `null` |
| `unit` | string | `byte` / `tensor` / `template` / `category` 等 |
| `reasons` | string[] | 最大 8。テンプレ全文・ exploit 手順を載せない |

**独立性**: `state=partial` は `supply_chain.flagged` や `security_inspection.detected` と独立（肯定と混同しない）。pickle パース失敗時は `SecurityAssessment.inconclusive` となりうる。

Jinja: `guard/jinja_scan.py` が regex と `Environment.parse` AST（`JinjaAstScanMeta`）を返す。scope 行 `jinja` はテンプレ本数ベースの走査統計。

---

## 9. `WeightComparison`（v1.4.0・Phase 16）

`ModelCompareResult.weight_comparison` — GGUF 静的比較の **数値サンプル**（blake2b 一致率は従来フィールドが正）。

```json
{
  "state": "partial",
  "sampled_tensors": 4,
  "eligible_tensors": 120,
  "mean_cosine": 0.998,
  "cross_quantization": false,
  "reasons": []
}
```

| フィールド | 型 | 意味 |
|---|---|---|
| `state` | string | `complete` \| `partial` \| `not_applicable` \| `not_checked` \| `error` |
| `sampled_tensors` | int | cosine 試行本数 |
| `eligible_tensors` | int | 名前・形状が揃った候補 |
| `mean_cosine` | float \| null | 成功サンプル平均。候補 0 や全スキップで `null` |
| `cross_quantization` | bool | 型不一致ペアあり |
| `reasons` | string[] | cap・予算・型不一致 |

上限: `WEIGHT_CMP_MAX_TENSORS=48`、`WEIGHT_CMP_MAX_BYTES=64MiB`、`WEIGHT_CMP_MAX_ELEMS=256`（`scan/weight_comparison.py`）。無検閲・派生元の **verdict フィールドは置かない**。

---

## 10. `ThetaPanel.sampling`（v1.4.0・Phase 16）

`ThetaPanel` 既存フィールドに加え `sampling: dict`（空は legacy）。

| キー | 型 | 意味 |
|---|---|---|
| `sampled_tensors` | int | 実際に読み込んだテンソル数 |
| `sampled_bytes` | int | 読み込み bytes 合計 |
| `total_tensors` | int | アーカイブ内テンソル総数 |
| `limits.max_tensors` / `limits.max_bytes` | int | cap 定数（64 / 64MiB） |
| `missing` | string[] | cap で読めなかった名前（上限件数あり） |

`scripts/evaluate_theta.py` の top-k 精度は **別契約**（sampling とは無関係）。

---

## 11. ベンチ・配布メタ（参照）

- 合成ベンチ JSON 契約: `scripts/benchmark_lib/`・件数・集計の人間向け正本 [`docs/benchmark/report.md`](benchmark/report.md)
- リリース manifest: `scripts/release_manifest.py` — [`docs/RELEASE.md`](RELEASE.md)・[`PHASE-17-distribution.md`](PHASE-17-distribution.md)
