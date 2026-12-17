# Phase 14 — 検査範囲の明示（v1.4.0 WS）

**状態**: **手元実装済み**（v1.4.0 統合）。**未公開リリース**。

## 目的

単独 `POST /api/analyze` / CLI `--analyze` の `InspectionJobResult.inspection_scope` で、各領域の **走査完了度** を返す。pickle/ZIP の cap 超過・パース不能・シャード欠損は、肯定検出と **独立** に `partial` / `not_checked` とする。

## 契約（正本: `model_genome/schema/report.py`）

```json
{
  "area": "pickle_zip",
  "state": "partial",
  "checked": 1,
  "total": 3,
  "unit": "zip_member",
  "reasons": ["zip entries 4096 exceed cap; scanned first 4096"]
}
```

`state`: `complete` | `partial` | `not_checked` | `not_applicable`

### API が返す `area`（単独 analyze・実装）

| `area` | 供給元 |
|---|---|
| `file_format` | `scan/security.py` `run_security_guard` |
| `pickle_zip` | 同上（`guard/pickle_scan.py`） |
| `gguf_header` / `gguf_shards` | `scan/pipeline.py` |
| `safetensors_header` | `scan/pipeline.py` |
| `tensor_sample` | `scan/pipeline.py` `_tensor_sample_scope` |
| `security_five` | `scan/security_audit.py`（5 カテゴリ要約行） |
| `jinja` | `scan/supply_chain.py` `_scope_jinja`（AST 走査数＋regex を **1 行に集約**） |
| `modelfile` / `tokenizer_config` | `scan/supply_chain.py` |

`web/app.js` の `INSPECTION_SCOPE_AREA_ORDER` には `jinja_ast`・`jinja_regex_fallback`・`sidecar`・`supply_chain_nine` もあるが、**現行バックエンドは上表のみ出力**。未出力ラベルは UI／HTML 用の表示順予約。

## Jinja（`guard/jinja_scan.py`）

- **regex**（ブロック単位）＋ **`Jinja2>=3.1.6` 必須** の `Environment().parse` のみ（`compile` / `render` 禁止）。
- `MAX_TEMPLATE_BYTES = 128 KiB`。超過は UTF-8 安全 prefix のみ解析；`JinjaAstScanMeta.ast_reason` に `template_too_large` 等。
- AST: `_MAX_AST_NODES = 50_000`、`_MAX_AST_DEPTH = 128` 超は `ast_state=partial`、`ast_node_or_depth_limit`。
- 構文エラーは検出ではなく **`ast_reason=syntax_error`**（positive 扱いしない）。
- `supply_chain` 行 `jinja` と `scan_chat_template` は同一入口。AST メタは `JinjaScanResult.ast`（`JinjaAstScanMeta`）。

## pickle / ZIP

- `MAX_ZIP_ENTRIES=4096`、`MAX_ZIP_PICKLE_BYTES=64MiB`／メンバー、`max_ops=50_000`（`pickle_scan.py`）。
- 先頭 pickle パース失敗・ZIP 不可読は `SecurityAssessment.inconclusive` と **`pickle_zip` scope が complete にならない**（`file_guard` warning 連動可）。

## tensor_sample

- GGUF Stage 1: サンプル blake2b 指紋のみ `partial`。
- Stage 2 完走かつシャード完備: `complete`（全テンソルハッシュ）。
- safetensors: ヘッダ preview のみ（ペイロードはハッシュしない）。

## UI・エクスポート（新フローなし）

- セキュリティビューに検査範囲表（`inspection-scope-host`）。履歴に `inspection_scope` 欠損時は legacy バナー（`i18n.js`）。
- `report_export.py` Inspection scope 節。`tests/test_scope_ui.py`・`tests/js/scope_harness.js`。

## 検出スコープと見逃し（サプライチェーン 9 行）

| # | `id` | 見るもの | 見逃し・inconclusive |
|---:|---|---|---|
| 1 | `metadata` | KV／メタ文字列パターン | cap 外・非文字列・URL は解決しない |
| 2 | `jinja` | regex＋AST（上記） | 難読化・動的 include・AST 未訪問ノード |
| 3 | `hidden` | 隠し指示様 regex | 言い換え・テンプレ外 |
| 4 | `system` | 偽ロール示唆 | 正当 system と曖昧区別 |
| 5 | `download_exec` | 取得・実行誘導様 | 間接表現 |
| 6 | `forced_tool` | 強制 tool 様 | 実装依存名 |
| 7 | `agent` | エージェント／昇格様 | 正当プロンプトとの境界 |
| 8 | `modelfile` | 同フォルダ `Modelfile` | 欠損＝`not_applicable` |
| 9 | `baseline` | 単独では未実施 | 比較 API のみ（Phase 13） |

偽陽性: regex／AST ヒューリスティック。偽陰性: 難読化・テンプレ外指示・サンプル未走査テンソル。

## 検証

```text
python -m pytest -q tests/test_inspection_scope.py tests/test_scope_ui.py tests/test_supply_chain.py
node tests/js/scope_harness.js
python TEST.py
```

## ロールバック

`inspection_scope` フィールド省略時、UI は節非表示または legacy 扱い（後方互換）。

## 参照

- [02-data-contracts.md §8](./02-data-contracts.md) · [PHASE-13-supply-chain.md](./PHASE-13-supply-chain.md)