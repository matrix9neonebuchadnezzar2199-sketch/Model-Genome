# Phase 13 — AI サプライチェーン静的検査（v1.3.0）

**状態**: 実装完了（手元検証済み）。**公開リリース・リモート CI・実機モデル・手動ビジュアルは未検証** — 本書はリリース宣言をしない。<br>
**正本版番号**: `pyproject.toml` → `1.3.0`<br>
**All_Status**: 集計の正本は [`docs/user-stories/summary.md`](user-stories/summary.md) および同時刻の [`test-results.csv`](user-stories/test-results.csv)（2026-12-17T09:50:03Z: **29 / 29 pass**, `fail: 0`）。

## ブリーフ 6 項目

1. **目的**: 既存 **5 カテゴリ重み検査**（`security_inspection`）に加え、GGUF KV・同フォルダ `tokenizer_config.json`・Ollama `Modelfile`・チャットテンプレを **9 行のオフライン正規表現／文字列ヒューリスティック** で監査し、`InspectionJobResult` / `ModelCompareResult` の `supply_chain` として返す。推論・Jinja 実行・ネットワーク取得なし。
2. **repo 構成**: ルート直下 `model_genome/`（`scan/supply_chain.py`・`guard/jinja_scan.py`・`guard/sidecar_read.py`）、`model_genome/schema/report.py`、`web/`、`tests/`、`docs/`。
3. **変更範囲（本 Phase）**: 上記モジュール、`model_genome/scan/{pipeline,compare}.py`、`model_genome/report_export.py`、`web/{index.html,app.js,i18n.js}`、`tests/test_supply_chain.py`、`tests/test_supply_chain_ui.py`、`tests/js/supply_chain_harness.js`、本書・`02-data-contracts.md`。
4. **完了条件**: 下記受入ゲート G1〜G5 を手元で満たすこと。G6（Architect 記録）・G7（マスター出荷判断）は **未**。
5. **テスト**: §04 の QA コマンド。件数・PASS は **実行ログを正** とし、本書はマスター報告のスナップショットを転記するのみ。
6. **優先順位**: 非実行・原本不変 > 「保証しない」UX > シャード／部分入力の明示（`partial` / `unavailable`）> 速度。

---

## 役割分担（分業の記録）

| 役割 | 担当 | 責務 |
|---|---|---|
| Architect | 設計・ゲート表・契約追記 | 01・02・05・受入定義 |
| Builder | 実装・単体テスト | 03・04 |
| マスター | 優先順位・実機確認・出荷 | G7 |

---

## 既存 5 カテゴリとの関係

**重み・構造** — `SecurityInspectionReport` / UI「セキュリティ検査」カード（`security-findings-host`）:

| # | `category` | 内容 |
|---:|---|---|
| 1 | `uncensored` | 拒否方向射影欠落 |
| 2 | `added_layer` | 未登録テンソル・独自層 |
| 3 | `added_patch` | 語彙パッチ・テンプレ異常（重み側連携） |
| 4 | `output_altering` | LM Head / 残差改変兆候 |
| 5 | `file_guard` | Pickle オペコード・GGUF 境界 |

**本 Phase — 9 行サプライチェーン** — JSON キー `supply_chain: SupplyChainCheck[]`。UI では **5 カテゴリより上**（`supply-chain-security-card` → `security-findings-host`）。README の人間向け表番号とスキーマ `id` の対応:

| 表 # | `SupplyChainCheckId` | 検査対象 | 手法（オフライン） |
|---:|---|---|---|
| 1 | `metadata` | GGUF KV / safetensors メタ文字列 | キー名・値のリスクパターン・URL 断片（**解決しない**） |
| 2 | `jinja` | `tokenizer.chat_template`・`tokenizer_config.json` | `guard/jinja_scan.py` **正規表現のみ** |
| 3 | `hidden` | 同上テンプレ・Modelfile `SYSTEM` | 隠し指示パターン |
| 4 | `system` | テンプレ・Modelfile | 偽ロール／system 上書き示唆 |
| 5 | `download_exec` | テンプレ・Modelfile | 取得・実行誘導パターン |
| 6 | `forced_tool` | テンプレ | 強制 tool / shell 呼び出し示唆 |
| 7 | `agent` | テンプレ・Modelfile | エージェント・権限昇格示唆 |
| 8 | `modelfile` | 同フォルダ `Modelfile` | `RUN`・`FROM http` 等（読取のみ） |
| 9 | `baseline` | 比較時: A vs B テンプレ SHA-256 | 単独解析では **`unavailable`** |

### `SupplyChainStatus`（正本: `report.py`）

`clear` | `flagged` | `partial` | `unavailable` | `error` | `not_applicable` | `changed` | `match`

- 単独: 行 1〜8 は B 相当（選択モデル）。行 9 は常に `unavailable`（比較未実施）。
- 比較: 行 1〜8 は **path_b（検査対象）** の独立スキャン。行 9 は **path_a（基準）** とのテンプレ指紋照合（`match` / `changed` / `partial` / `unavailable`）。Modelfile は baseline 行の対象外。
- 欠損・旧 JSON・空配列: UI / HTML は 9 行を **`unavailable` で補完**（`normalizeSupplyChainRows`）。

### 同梱探索規則（実装: `gather_supply_chain_context`）

- 対象形式: `gguf` / `safetensors` のみ同梱読取。他は `not_applicable` / `skipped`。
- **親ディレクトリのみ**（再帰なし）: `tokenizer_config.json`（`sidecar_read.read_tokenizer_config`）、`Modelfile`（`read_bounded_text`）。
- テンプレ集約: シャード GGUF の `tokenizer.chat_template`、`tokenizer_config` の `chat_template` / `chat_templates` マップ。
- 上限: テンプレ・Modelfile 各 **128 KiB** 超は切り詰め → `partial` / evidence に truncated 注記。
- 分割 GGUF: 欠損シャード時 `shard_partial` → 該当行 `partial`。
- `reconcile_with_security`: `axes.security_assessment == template_anomaly` 時、クリアな `jinja` / `hidden` を `flagged` / `partial` に昇格（生テンプレ全文は evidence に載せない）。

---

## 開発 Plan（01〜06）

### 01 要件整理

- **制約**: Phase 00〜12 と同一の非実行境界。`eval`・テンプレート実行・live IoC 解決なし。
- **単一危険度％なし** — 5 カテゴリと 9 行は独立。
- **保証しない**: 手がかり提示のみ。偽陽性・偽陰性あり（README・`i18n` help.security.*）。
- **SC-9 相当（`baseline`）**: ユーザー選択 A vs B。**ベンダー公式テンプレ自動照合なし**。
- **受入（機能）**: `POST /api/analyze` / `POST /api/compare` / CLI / HTML エクスポートに `len(supply_chain) == len(SupplyChainCheckId)`（9）。各要素は `id` + `status` + `evidence[]`（最大 8 件）。

### 02 実装計画・依存

```text
schema/report.py (SupplyChainCheckId, SupplyChainStatus, SupplyChainCheck)
  → guard/jinja_scan.py + guard/sidecar_read.py
  → scan/supply_chain.py (gather / inspect / compare)
  → scan/pipeline.py (analyze_path)
  → scan/compare.py (compare_models)
  → broker/app.py / cli.py（透過）
  → report_export.py（HTML 表・エスケープ）
  → web/* + tests/*
```

### 03 コーディング（状態）

| ID | 内容 | 状態 |
|---|---|:---:|
| T1 | `supply_chain.py` SC 1〜8 + baseline 単独 | 済 |
| T2 | `jinja_scan.py`（regex、docstring） | 済 |
| T3 | `pipeline.py` 付与 + `reconcile_with_security` | 済 |
| T4 | `compare.py` `compare_supply_chain` | 済 |
| T5 | `web` 9 行パネル・i18n・`SUPPLY_CHAIN_IDS` 同期 | 済 |
| T6 | `report_export.py` Supply-chain static safety 節 | 済 |
| T7 | README 9 項表・本書・`02` 契約 | 済 |

### 04 テスト・検証

**ユーザーストーリー（All_Status 正本）**

| story_id | 範囲 | `test-results.csv` |
|---|---|:---:|
| `DNA-027` | `tests/test_supply_chain.py` バックエンド | pass |
| `DNA-028` | UI 契約 + `tests/js/supply_chain_harness.js` | pass |
| `DNA-029` | HTML エクスポート・エスケープ | pass |

**手元エビデンス（2026-12-17・Windows）**

| 検査 | 結果 |
|---|---|
| `python -m pytest -q` | 220 passed, 3 skipped |
| `python TEST.py` | 28 passed |
| `python -m ruff check model_genome tests scripts` | pass |
| `node --check web/*.js` + `poll_job_harness.js` + `supply_chain_harness.js` | 7 + 6 pass（ハーネス stdout `ok`） |
| wheel オフライン | 新規モジュール・`web/`・参照同梱を目視 |
| PyInstaller EXE | `1.3.0` ビルド、合成 GGUF で 9 行・`hidden` `flagged` を確認 |
| `python scripts/run-user-story-tests.py` | `summary.md` **29 pass / 0 fail**（`DNA-027`〜`029` 含む） |

**QA コマンド（リポジトリルート）**

```powershell
python -m pip install -e ".[dev]"
python -m ruff check model_genome tests scripts
python -m pytest -q
python TEST.py
node --check web/i18n.js web/schematic.js web/app.js
node tests/js/poll_job_harness.js
node tests/js/supply_chain_harness.js
python scripts/run-user-story-tests.py
```

リモートは `.github/workflows/ci.yml` と同順（Windows）。**本セッションでは GitHub Actions 未確認。**

**未検証（明示）**: ブラウザ手動ビジュアル、実インシデントモデル、CI 緑、PyPI / 公開 EXE 配布。

### 05 レビュー観点

- [x] テンプレ実行・HTTP GET・pickle 実行なし（静的読取のみ）
- [x] baseline 行がベンダー公式照合と誤読されない UI 文言（`hintCompare` / `baselineHint`）
- [x] `unavailable` / `partial` が「全件クリア」と混同されない（レビュー対象ステータス分離）
- [x] `evidence` の HTML はエスケープ（`test_export_html_from_typed_reports_and_api`）
- [x] `added_patch`（重み）と `jinja`（設定）の責務分離は README 表で説明

### 06 資産化

- 本ファイル、`docs/02-data-contracts.md` §7、`CHANGELOG.md` `[1.3.0]`、README 日英（9 項・免責）
- user-stories: 全 **29** ストーリー pass（`summary.md` 正本）
- **出荷**: マスター G7 までタグ・公開宣言しない

---

## 受入ゲート

| ID | ゲート | 検証 | 状態 |
|---|---|---|:---:|
| G1 | `/api/version` = パッケージ版 `1.3.0` | pytest API / `TEST.py` | 手元済 |
| G2 | analyze に 9 行 `supply_chain` | `test_supply_chain.py`・API | 手元済 |
| G3 | compare + `baseline` 行 | `compare_supply_chain` / `test_compare_models_includes_supply_chain` | 手元済 |
| G4 | UI 9 行・順序 | `DNA-028`・Node harness | 手元済 |
| G5 | wheel / EXE が `web/` 解決 | 手元ビルド目視・合成 GGUF | 手元済 |
| G6 | Architect レビュー記録 | PR / チャット要約 | 未 |
| G7 | マスター release sign-off | 明示指示 | 未 |

---

## リスク・ロールバック

| リスク | 緩和 |
|---|---|
| regex 偽陽性 | `jinja_scan` 例外ルール・`flagged` は人力確認前提 |
| 偽陰性・難読化 | 「保証しない」・単一指標化しない |
| 同フォルダ設定の取り違え | README 同フォルダ注意・evidence に論理ソース名 |
| baseline 誤解 | A＝ユーザー基準、ベンダー照合なし |
| 大容量 sidecar | 128 KiB cap → `partial` / `unavailable` |

**ロールバック**: `supply_chain.py` と schema の `supply_chain` フィールドを除去し、`pipeline` / `compare` の呼び出しを戻す。UI は空配列時 9 行 `unavailable` のため、旧クライアントはフィールド省略でも表示破綻しにくい（後方互換は「行が無い＝未実施」扱い）。

---

## 参照

- スキーマ正本: `model_genome/schema/report.py`
- 実装: `model_genome/scan/supply_chain.py`
- Jinja regex: `model_genome/guard/jinja_scan.py`
- 5 カテゴリ: `model_genome/scan/security_audit.py`
- 契約: `docs/02-data-contracts.md` §7