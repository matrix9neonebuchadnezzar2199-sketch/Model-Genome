# Phase 06 — 段階的分析エンジン＋実機 8 欠陥修正 (v0.7.0)

**状態**: 実装対象 (v0.7.0)  
**根拠**: `H:\Strata-data\models` 実機ベンチマーク（最大 52.3 GB GGUF）で露呈した 8 欠陥  
**担当**: `grok-4.7-high` 実装 / `claude-opus-5-5-high` 管理レビュー

## 1. 目的

50 GB 超の配布 LLM 重みを **推論実行せず・RAM 200 MB 目安** で段階的に解析し、DNA 鑑定・MoE 配置・無検閲検出・2 モデル比較の**判定精度**を実機水準に引き上げる。

## 2. 段階（Stage 0 / 1 / 2）

| Stage | 名称 | 読込 | 時間目安 | 内容 |
|---|---|---|---|---|
| 0 | Header Triage | 数 MB | &lt; 0.2 s | GGUF/safetensors ヘッダ、split メタ、破損検知、Jinja、controlvector 識別 |
| 1 | Sampled Analysis | ≤ 200 MB | 1–3 s | MoE gate 部分デコード、残差行サンプル射影、DNA シャード合算、比較 3 点指紋 |
| 2 | Deep Verify（任意） | ストリーム | 非同期 | 4 MiB バッファ全量 blake2b、進捗・キャンセル |

同期 `POST /api/analyze`・`POST /api/compare` は **Stage 0+1** のみ。Stage 2 はジョブ API。

## 3. 実機 8 欠陥と対策

| ID | 現象 | 対策ファイル |
|---|---|---|
| D1 | 比較で WS 66.8 GB | `compare.py` — 3 点指紋（Stage 1）、`jobs.py` — ストリーム全量（Stage 2） |
| D2 | MoE 常に 0 | `expert_genre.py`, `dequant.py` — ne0×ne1、F32/BF16/Q8_0 |
| D3 | 無検閲・controlvector 未検出 | `patch_probes.py`, `pipeline.py` |
| D4 | Jinja 偽陽性・bounds 握り潰し | `jinja_scan.py`, `security.py` |
| D5 | `.gguf.part` を正常扱い | `gguf_reader.py` — Q2_0 geometry、空名・重複 offset |
| D6–D7 | DNA 誤判定・シャード未統合 | `dna_diff.py`, `gguf_shard.py` |
| D8 | nextn 誤警告・norm 分類 | `security_audit.py`, `pipeline.py` |

## 4. API 追加（v0.7.0）

| Method | Path | 説明 |
|---|---|---|
| `POST` | `/api/jobs/deep-analyze` | `{"path": "..."}` → `{"job_id": "..."}` |
| `POST` | `/api/jobs/deep-compare` | `{"path_a","path_b"}` → `{"job_id"}` |
| `GET` | `/api/jobs/{job_id}` | 進捗・結果・`status`: queued/running/completed/cancelled/failed |
| `POST` | `/api/jobs/{job_id}/cancel` | キャンセル要求 |

`InspectionJobResult` / `ModelCompareResult` に追加（後方互換・デフォルト付き）:

- `analysis_stage`: `"stage1_sampled"` | `"stage2_full"`
- `can_deep_verify`: `true`
- `shard_info`: `{ "paths": [], "combined_bytes": 0, "split_count": 0 }`（任意）

## 5. 完了条件

- 実機 12 対象スキャン＋`Qwen4-shard1` vs `trunk40` Stage 1 が RSS ≤ 300 MB・5 s 以内
- 8 欠陥解消（計画書 01 節と同じ）
- `TEST.py` / `pytest` / user-stories / EXE v0.7.0 スモーク PASS

## 6. 関連

- [02-data-contracts.md](./02-data-contracts.md) — JSON 契約正本
- [01-architecture.md](./01-architecture.md) — 非実行境界