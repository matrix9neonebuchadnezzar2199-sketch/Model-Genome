# LLM-DNA 設計書索引（00-index）

配布 LLM 重み（GGUF / safetensors / LoRA / `.pt`・`.bin`）を**推論実行せず**に静的検査するローカル解析ツール `LLM-DNA` の全体設計および Phase 別実装計画の正本索引です。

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

## 設計ボード・QA・履歴

- [design-board.html](./design-board.html) — 概念図（ER）＋画面モック承認ボード
- [mockup.html](./mockup.html) — Qwen3.8FN 試験疑似データ搭載 静的画面モック
- [domain-model.json](./domain-model.json) — ドメインモデル JSON 正本
- [user-stories/README.md](./user-stories/README.md) — All_Status ユーザーストーリー QA
- [2026-12-09_開発日記.html](./2026-12-09_開発日記.html) — 開発日記（詳細 HTML）
