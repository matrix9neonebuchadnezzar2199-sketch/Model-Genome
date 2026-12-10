# Model-Genome 全体設計書（01-architecture）

## ブリーフ 6 項目

1. **目的**: 配布 LLM 重みファイル（GGUF / safetensors / LoRA / pickle 系）を**一切推論実行・デシリアライズ実行せず**、1 画面で「系統・近縁モデル（何％近いか）」「セキュリティ検査（無検閲・追加された層・追加されたパッチ・出力改変層・非実行ガード）」「アーキテクチャブロック詳細」「MoE エキスパート配置＆個別詳細」「層別差分・2 モデル比較」を根拠付きで可視化するローカル解析ツールを完成させる。
2. **repo 構成**: `H:\CURSOR\Model-Genome` 単一 Python + Static Web パッケージ（`model_genome/{guard,parsers,scan,schema,broker,cli.py}`, `web/`, `data/references/`, `docs/`, `tests/`, `scripts/`, `TEST.py`）。
3. **変更範囲**:
   - **触ってよい**: `H:\CURSOR\Model-Genome\**`（`model_genome/`, `web/`, `tests/`, `docs/`, `scripts/`, `TEST.py`, `pyproject.toml`, `CHANGELOG.md`, `README.md`）、および完了時の `.cursor/カタログ.html` と `ObsidianVault/90_DevLog/`。
   - **触らない**: `H:\CURSOR\Strata\**`（基準指紋の参照元だが完全読み取り専用）、実マルウェア検体・外部ネットワークへの自動 DL（fail-closed 維持）。
4. **完了条件**:
   - Phase 01〜04 の全機能（深層 GGUF/Safetensors 静的検査・2 モデル比較 `/api/compare`・本番 UI 7 ビュー完全パリティ・テスト拡充）が実装され、
   - `python TEST.py`（PROBE-01〜09）、`python -m pytest -q`、`python scripts/run-user-story-tests.py`、`node --check` が全件通過し、
   - `claude-opus-5-5-high` による管理レビューで重大欠陥ゼロが確認され、`v0.4.0` として版・カタログ・開発日記が同期されていること。
5. **テスト**: `TEST.py` 能力プローブ 9 本、`pytest` ユニット＋API 統合テスト、`scripts/run-user-story-tests.py`（All_Status）、`node --check` 構文検証。
6. **優先順位**: 安全性（完全非実行・原本不変・fail-closed） > 根拠の正確さ（静的推定の明示・5 軸分離） > 保守性 > 速度。

---

## 開発 Plan（01〜06）

### 01 要件整理（Architect）
- **絶対制約**:
  - `pickle.load` / `torch.load(weights_only=False)` / `eval` / `exec` / モデル推論 forward / Jinja テンプレート実行を一切禁止。
  - 解析前後のファイル SHA-256・サイズ・mtime 不変を `GuardedHandle` で保証。
  - 単一の「危険度％」を作らない。安全性は 5 軸レポート＋セキュリティ検査 5 カテゴリ（`uncensored` / `added_layer` / `added_patch` / `output_altering` / `file_guard`）で独立表示する。
  - MoE エキスパート配置は「静的語彙親和性による推定（実推論発火率ではありません）」と常時明記する。
  - Tier 2（Theta-1B）は Gate C2 未充足時 fail-closed とし、自動ダウンロードしない。
- **受入条件**:
  - 実 GGUF / Safetensors ファイル解析でも、設計ボードと同等の 7 ビュー（概要・アーキテクチャ・DNA 鑑定・セキュリティ検査・エキスパート配置・レイヤー差分・無検閲/言語パッチ）と右ドロワー 3 タブが破綻なく動作すること。
  - 2 つの GGUF ファイルを `POST /api/compare` または `model-genome --compare A B` で比較し、共通テンソル一致率・層別差分・追加/削除テンソル・出力改変影響を返せること。

### 02 実装計画（Architect）
- **Phase 00（済）**: 非実行ガード・GGUF ヘッダパーサ・5 軸基本エンジン・Strata 12 モデル構造指紋・Qwen3.8FN 設計ボード（v0.1.0〜v0.3.0）。
- **Phase 01（深層検査エンジン）**: `schema/report.py` 拡張（`BlockNode` 詳細フィールド、`LayerDeltaItem`、`ExpertCell.anchor_tokens`）、`parsers` / `guard/safetensors_scan.py` のテンソルメタ抽出強化、`scan/expert_genre.py` マルチ層サンプリング＆代表アンカー語彙生成、`scan/pipeline.py` でブロック詳細・層別差分を構築。
- **Phase 02（2 モデル比較＆セキュリティ連携）**: `scan/compare.py` 新設（2 ファイル間 blake2b テンソル差分・追加層/削除層・出力改変判定）、`scan/security_audit.py` へ `target_block_id` と Safetensors 未登録層判定を追加、`broker/app.py` へ `POST /api/compare`、`cli.py` へ `--compare` 追加。
- **Phase 03（本番 UI フルパリティ）**: `web/index.html`, `web/styles.css`, `web/app.js` を設計ボード水準へ刷新。7 ビュー全実装、ブロッククリック→右ドロワー 3 タブ連動、セキュリティ検査→ブロック遷移、エキスパート層切替・4 モード・6 ジャンル絞り込み・KPI 4 枚・個別詳細＋ブロック遷移＋JSON コピー、レイヤー差分＆2 モデル比較フォーム。
- **Phase 04（QA・管理レビュー・リリース）**: `tests/test_compare_and_deep.py` 新設、`TEST.py` PROBE-08/09 追加、`scripts/user_story_catalog.py` DNA-008〜010 追加、`claude-opus-5-5-high` 管理レビュー、`v0.4.0` 版上げ＆資産化。

### 03 コーディング（Builder: `grok-4.7-high`）
- 実行順序:
  1. **Wave 1**: Phase 01（Schema・深層スキャン・`pipeline.py`）を `grok-4.7-high` で実装し既存テスト通過確認。
  2. **Wave 2（並列）**: Phase 02（`compare.py`, `security_audit.py`, `broker/app.py`, `cli.py`）と Phase 03（`web/index.html`, `web/styles.css`, `web/app.js`）を独立した 2 つの `grok-4.7-high` ワーカーで並列実行（変更ファイル完全非重複）。
  3. **Wave 3**: Phase 04（テスト・PROBE・user-stories・版番号・CHANGELOG）を `grok-4.7-high` で実行。

### 04 テスト（Builder / 親統合）
- `cd H:\CURSOR\Model-Genome; python TEST.py` — `PROBE-01`〜`PROBE-09` 全件 PASS
- `cd H:\CURSOR\Model-Genome; python -m pytest -q` — 全テスト PASS（0 failed）
- `cd H:\CURSOR\Model-Genome; python scripts/run-user-story-tests.py` — exit 0（`DNA-001`〜`DNA-010`）
- `node --check` — `web/app.js` および `docs/mockup.html` インライン JS の構文エラーゼロ
- 失敗時は `claude-opus-5-5-high` が調査・修正方針を確定する。

### 05 レビュー（Architect / Reviewer: `claude-opus-5-5-high`）
- `00-karpathy-guidelines.mdc §0`（Trace / Pessimistic / No Silent Failure）に基づき以下を監査:
  - 非実行ポリシー違反（`pickle.load` / `eval` / 外部通信）の有無
  - 大容量ファイル時の OOM・未境界スライス・mmap リークの有無
  - 例外握り潰し・フロントエンド XSS（`innerHTML` へファイル名/テンソル名を無エスケープ挿入していないか）
  - スキーマ契約（`02-data-contracts.md`）と UI 実装（`web/app.js`）のフィールド名一致

### 06 資産化
- `docs/00-index.md`, `docs/01-architecture.md`, `docs/02-data-contracts.md`, `docs/PHASE-00〜04.md`
- `docs/domain-model.json` / `docs/design-board.html` 同期
- `pyproject.toml` (`0.4.0`)・`CHANGELOG.md`・`README.md`・`docs/user-stories/*`
- `.cursor/カタログ.html`（`LLM-DNA` → `0.4.0`）を `cursor-config` へ commit & push
- 二層開発日記（`docs/2026-12-09_開発日記.html`・`ObsidianVault/90_DevLog/2026-12-09.md`・`_index.md`）

---

## システム構成図

```text
[Local File(s): .gguf / .safetensors / .pt / .bin]
        │ (Read-only open + SHA-256 before/after + mmap)
        ▼
┌──────────────────────────────────────────────────────────┐
│ model_genome/guard/  (Zero-Execution Guard)                   │
│  - file_guard.py      : 原本不変検証・読み取り専用 mmap    │
│  - pickle_scan.py     : pickletools 静的オペコード監査     │
│  - safetensors_scan.py: JSON ヘッダ境界＋テンソルメタ抽出 │
│  - jinja_scan.py      : chat_template AST 静的検査        │
└───────────────┬──────────────────────────────────────────┘
                ▼
┌──────────────────────────────────────────────────────────┐
│ model_genome/parsers/ & model_genome/scan/ (Tier 1 & Gate C2)      │
│  - gguf_reader.py     : GGUF v2/v3 ヘッダ・テンソル索引   │
│  - dna_diff.py        : blake2b 一致＋構造幾何 Top-5 ％   │
│  - patch_probes.py    : 拒否方向射影・LM Head 語彙抑制    │
│  - expert_genre.py    : マルチ層 MoE 静的親和＋詳細指標   │
│  - security_audit.py  : 5 カテゴリ検査＋ブロック紐付け    │
│  - compare.py         : 2 モデル間テンソル静的差分比較    │
│  - theta_adapter.py   : Theta-1B 128D (Gate C2 fail-closed)│
└───────────────┬──────────────────────────────────────────┘
                ▼
┌──────────────────────────────────────────────────────────┐
│ model_genome/broker/app.py (FastAPI) & model_genome/cli.py         │
│  - GET  /api/version                                     │
│  - GET  /api/diagnose                                    │
│  - POST /api/analyze                                     │
│  - POST /api/compare                                     │
│  - GET  /api/fixture/qwen38fn?variant=orig|swift_abl|ja_patch │
└───────────────┬──────────────────────────────────────────┘
                ▼
┌──────────────────────────────────────────────────────────┐
│ web/ (3-Pane Cyber UI — 7 Views + 3-Tab Right Drawer)    │
│  - Sidebar: 7ビューナビ + 常設セキュリティ検査 + 諸元     │
│  - Center : 概要/アーキ/DNA鑑定/セキュリティ/MoE/差分/パッチ│
│  - Drawer : 5軸レポート + 詳細/根拠/系譜 3タブ + Theta    │
└──────────────────────────────────────────────────────────┘
```
