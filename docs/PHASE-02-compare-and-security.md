# PHASE 02 — 2 モデル静的比較エンジン＆セキュリティ検査ブロック連携

## 担当
- 実装ワーカー: `grok-4.7-high`（Phase 01 完了後、Phase 03 と並列実行）
- 管理レビュー: `claude-opus-5-5-high`

## 目的
2 つのモデルファイル（例: 原版 GGUF と改変疑い GGUF）を**非実行**で突き合わせる静的差分比較 API・CLI を実装し、セキュリティ検査 5 カテゴリをアーキテクチャブロック詳細および Safetensors 未登録層検知へ完全に連携させる。

## 変更対象ファイル（Phase 03 の `web/*` と完全非重複）
1. `model_genome/scan/compare.py`（新規）
2. `model_genome/scan/security_audit.py`
3. `model_genome/broker/app.py`
4. `model_genome/cli.py`

## 詳細仕様

### 1. `model_genome/scan/compare.py`（新規）
`compare_models(path_a: str, path_b: str) -> ModelCompareResult`:
- 両ファイルを必ず `GuardedHandle.open()`（読み取り専用 mmap + 前後 SHA-256 検証）で開き、`finally` で確実に `mmap.close()` / `handle.close()` する。
- 形式判定（`detect_format`）を行い、GGUF 同士なら全テンソル（最大 2000 テンソル）の `blake2b` ハッシュを比較する。
  - `common_tensors`, `identical_tensors`, `modified_tensors`, `similarity_pct`（`common > 0` なら `round(identical / common * 100.0, 1)`）
  - `added_in_b`: B にのみ存在するテンソル名（最大 64 件）
  - `removed_in_b`: A にのみ存在するテンソル名（最大 64 件）
  - `output_altering_changes`: 差分または追加されたうち `output.weight` / `output_hc_` / `lm_head` / `mtp.` / `attn_output` / `ssm_out` に該当するテンソル名（最大 32 件）
  - `layer_diffs`: `blk.<N>` ごとに `LayerDeltaItem` を集計（差分がある層を優先して最大 48 層）
  - `modified_sample`: 差分テンソル詳細（`CompareTensorDiff`、最大 48 件、`role` は `residual_patch` / `head_patch` / `other`）
- Safetensors 同士の場合はヘッダの `tensor_names`・`dtype`・ペイロード範囲 `blake2b` で同等に比較する（ペイロード読み取りも `mmap` 範囲チェック付き）。
- 非対応形式（pickle 等）は実行せず `ValueError` を送出し、API で 400 を返す。
- 両ファイルの `verify_unchanged()` が True であることを `notes` に記録する。

### 2. `model_genome/scan/security_audit.py`
- 全 5 カテゴリの `SecurityFindingItem` に適切な `target_block_id` を設定する:
  - `uncensored` → `"blocks"`
  - `added_layer` → `"ple"`（`ple`/`custom` 含む場合）または `"blocks"`
  - `added_patch` → `"head"`（`ja_vocab_patch` / `lora_baked_head` の場合）または `"blocks"`
  - `output_altering` → `"head"`（`output` 系テンソル含む場合）または `"blocks"`
  - `file_guard` → `"embed"`
- `safetensors_meta: dict | None = None` の省略可能キーワード引数を追加し、`gf is None` でも Safetensors の `custom_tensors` がある場合は `added_layers_status = "warning"` として検出できるようにする（既存呼び出しシグネチャ互換を維持）。

### 3. `model_genome/broker/app.py`
- `CompareRequest(BaseModel)`: `path_a: str`, `path_b: str`
- `POST /api/compare` を追加:
  - 両ファイル存在チェック（無ければ 400 `file not found: ...`）。
  - `compare_models(str(pa), str(pb)).model_dump()` を返却。`ValueError` は 400 に変換。

### 4. `model_genome/cli.py`
- `--compare PATH_A PATH_B` オプションを追加し、2 モデル比較結果 JSON を標準出力へ出力する。

## 完了定義（Definition of Done）
- 既存 `TEST.py` / `pytest` が全て PASS する。
- 2 つの合成 GGUF（1 テンソルだけ改変＋1 カスタム層追加）を `compare_models()` および `POST /api/compare` に渡すと、`identical_tensors` / `modified_tensors` / `added_in_b` / `output_altering_changes` / `layer_diffs` が正確に返り、元ファイル SHA-256 が不変である。
- `model-genome --compare A B` が終了コード 0 で有効 JSON を出力する。
