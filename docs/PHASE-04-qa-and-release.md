# PHASE 04 — QA・能力プローブ拡充・管理レビュー・v0.4.0 リリース

## 担当
- 実装ワーカー（テスト・カタログ・版上げ）: `grok-4.7-high`
- 管理レビュー: `claude-opus-5-5-high`

## 目的
Phase 01〜03 の全成果を自動テスト・能力プローブ・All_Status ユーザーストーリーで裏付け、Opus 管理レビューを通過したうえで `v0.4.0` をリリースする。

## 変更対象ファイル
1. `tests/test_compare_and_deep.py`（新規）
2. `tests/test_dna_lineage.py`（版アサーション `0.4.0` 更新）
3. `TEST.py`（`PROBE-08` 2 モデル比較、`PROBE-09` 深層ブロック詳細・層別差分・Safetensors カスタム層を追加）
4. `scripts/user_story_catalog.py`（`DNA-004` を `v0.4.0` に更新、`DNA-008` ブロック詳細・`DNA-009` 2 モデル静的比較・`DNA-010` 7 ビュー切替と右ドロワー連動を追加）
5. `pyproject.toml`（`version = "0.4.0"`）
6. `CHANGELOG.md`（`## [0.4.0] - 2026-12-09` 追記）
7. `README.md`（`--compare` と `docs/00-index.md` へのリンク追記）

## テスト項目（`tests/test_compare_and_deep.py`）
1. **深層ブロック＆層別差分**: 合成 GGUF 解析で `flow` 5 ブロックに `tensor_count`/`summary` が入り、`layer_deltas` が生成されること。
2. **マルチ層 MoE エキスパート**: 2 層の `ffn_gate_inp.weight`（Q8_0）を持つ合成 GGUF で `sampled_layers` が 2 層になり、`anchor_tokens`・`high_impact_count` が設定されること。
3. **Safetensors カスタム層検知**: 最小有効 Safetensors ファイル（標準テンソル + `custom_inject.weight`）を `analyze_path` に渡すと、`security_inspection.added_layers_status == "warning"` かつ `metadata["tensor_count"] == 2` になること。
4. **2 モデル静的比較 API & CLI**: ベース GGUF と 1 テンソル改変＋1 追加層 GGUF を `POST /api/compare` に渡すと、`identical_tensors`, `modified_tensors == 1`, `added_in_b`, `output_altering_changes`, `layer_diffs` が正しく返り、原本 SHA-256 が不変であること。また存在しないパスで HTTP 400 を返すこと。
5. **セキュリティ検査 `target_block_id`**: 3 つの Qwen3.8FN 疑似シナリオすべてで全 finding に有効な `target_block_id`（`embed|ple|blocks|norm|head`）が入ること。

## 完了定義（Definition of Done）
- `python TEST.py` → `PROBE-01`〜`PROBE-09` 全件 OK
- `python -m pytest -q` → 全テスト PASS（0 failed）
- `python scripts/run-user-story-tests.py` → exit 0（`DNA-001`〜`DNA-010`）
- `node --check web/app.js` → exit 0
- `claude-opus-5-5-high` 管理レビューで重大欠陥ゼロ
- `.cursor/カタログ.html`（`0.4.0`）・二層開発日記・`design-board.html` が同期完了
