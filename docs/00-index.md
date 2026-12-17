# Model-Genome 設計書索引（00-index）

配布 LLM 重み（GGUF / safetensors / LoRA / `.pt`・`.bin`）を**推論実行せず**に静的検査するローカル解析ツール **Model-Genome**（リポジトリ・フォルダ・パッケージ `model_genome`）の全体設計および Phase 別実装計画の正本索引です。

## 全体設計

- [01-architecture.md](./01-architecture.md) — 全体設計書（ブリーフ 6 項目・開発 Plan 01〜06・システム構成・非実行セキュリティ境界・モジュール責務・AI 分業体制）
- [02-data-contracts.md](./02-data-contracts.md) — API・Pydantic データ契約（`/api/version` / `/api/diagnose` / `/api/analyze` / `/api/compare` / `/api/fixture/qwen38fn`、5 軸・DNA 鑑定・セキュリティ検査・ブロック詳細・層別差分・エキスパート詳細）
- [design-decisions.md](./design-decisions.md) — UI デザイン選定根拠（`cyber` / `template-cyber`）

## Phase 別計画

| Phase | 文書 | 状態 | 主担当（実装 / レビュー） |
|---|---|---|---|
| Phase 00 | [PHASE-00-foundation.md](./PHASE-00-foundation.md) | 完了 (v0.1–v0.3) | 基盤・非実行ガード・設計ボード・基本エンジン |
| Phase 01 | [PHASE-01-deep-inspection.md](./PHASE-01-deep-inspection.md) | 完了 (v0.4) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 02 | [PHASE-02-compare-and-security.md](./PHASE-02-compare-and-security.md) | 完了 (v0.4) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 03 | [PHASE-03-ui-full-parity.md](./PHASE-03-ui-full-parity.md) | 完了 (v0.4) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 04 | [PHASE-04-qa-and-release.md](./PHASE-04-qa-and-release.md) | 完了 (v0.4) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 05 | [PHASE-05-portable-exe.md](./PHASE-05-portable-exe.md) | 完了 (v0.5) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 06 | [PHASE-06-progressive-and-accuracy.md](./PHASE-06-progressive-and-accuracy.md) | 完了 (v0.7) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 07 | [PHASE-07-runtime-and-precision.md](./PHASE-07-runtime-and-precision.md) | 完了 (v0.8) | `grok-4.7-high` / `claude-opus-5-5-high` |
| Phase 08 | [PHASE-08-dequant-and-probes.md](./PHASE-08-dequant-and-probes.md) | 完了 (v1.0) | 量子化行デコード・真語彙 MoE・拒否プローブ |
| Phase 09 | [PHASE-09-reference-enrollment.md](./PHASE-09-reference-enrollment.md) | 完了 (v1.0) | ローカル指紋登録 API/UI |
| Phase 10 | [PHASE-10-export-and-history.md](./PHASE-10-export-and-history.md) | 完了 (v1.0) | HTML/JSON 出力・履歴 |
| Phase 11 | [PHASE-11-v1-release.md](./PHASE-11-v1-release.md) | 完了 (**v1.0.0**) | QA・EXE・文書同期 |
| Phase 12 | [PHASE-12-model-genome-ui.md](./PHASE-12-model-genome-ui.md) | 完了 (**v1.1.0**) | リブランド・構成図・i18n・コントラスト |
| Phase 13 | [PHASE-13-supply-chain.md](./PHASE-13-supply-chain.md) | 進行中 (**v1.3.0**・検証待ち) | Architect レビュー / Composer 実装 — 9 項目サプライチェーン監査・`supply_chain` API |

## ロードマップ（v1.4.0 統合増分）

- [ROADMAP.md](./ROADMAP.md) — v1.4.0 統合増分・検証コマンド・外部独立検証（IV）延期
- [RELEASE.md](./RELEASE.md) — pin ビルド・`release_manifest.py` 手順
- [docs/benchmark/report.md](./benchmark/report.md) — 合成ベンチ数値正本

| Phase | 文書 | 状態 | 要点 |
|---|---|---|---|
| Phase 14 | [PHASE-14-reliability.md](./PHASE-14-reliability.md) | 手元実装 (**v1.4.0** WS) | `inspection_scope`・`jinja_scan` AST＋regex |
| Phase 15 | [PHASE-15-benchmark.md](./PHASE-15-benchmark.md) | 手元実装 (**v1.4.0** WS) | `benchmark.py`・`report.md` 正本・IV-2 延期 |
| Phase 16 | [PHASE-16-comparison.md](./PHASE-16-comparison.md) | 手元実装 (**v1.4.0** WS) | `weight_comparison`・Theta `sampling`・`evaluate_theta.py` |
| Phase 17 | [PHASE-17-distribution.md](./PHASE-17-distribution.md) | 手元実装 (**v1.4.0** WS) | **MIT (2026-12-17)**・`SECURITY.md`・`release_manifest.py` |

**v1.4.0 は手元統合済み・公開リリースは未。** `1.3.0` 時点の `ci.yml` はリモート成功済み。

## 設計ボード・QA・履歴

- [design-board.html](./design-board.html) — 概念図（ER）＋画面モック承認ボード
- [mockup.html](./mockup.html) — Qwen3.8FN 試験疑似データ搭載 静的画面モック
- [domain-model.json](./domain-model.json) — ドメインモデル JSON 正本
- [user-stories/README.md](./user-stories/README.md) — All_Status ユーザーストーリー QA
- [2026-12-09_開発日記.html](./2026-12-09_開発日記.html) — 開発日記（詳細 HTML）
