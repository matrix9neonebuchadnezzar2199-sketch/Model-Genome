# Phase 07 — Theta ランタイム接続と判定精度 (v0.8.0)

**状態**: 完了 (v0.8.0)  
**根拠**: Stage 1 は低メモリのまま待ち、Stage 2 でだけ Theta 近傍と全量ハッシュを行う。破損ファイル・第2シャード・dflash 草案を誤同定しない  
**担当**: `grok-4.7-high` 実装 / `claude-opus-5-5-high` 管理レビュー

## ブリーフ 6 項目

1. **目的**: 推論・pickle 実行をせず、Theta（`wsl-theta` + `population.parquet` の 128D 近傍）を Stage 2 だけで接続し、DNA・シャード・草案モジュールの誤判定を止める。
2. **repo 構成**: `H:\CURSOR\Model-Genome`（`model_genome/scan`, `model_genome/theta`, `data/references/fingerprints.json`, `web/`, `tests/`, `TEST.py`, `scripts/build_exe.py`）。
3. **変更範囲**:
   - **触ってよい**: `model_genome/scan/{pipeline,compare,jobs,dna_diff,security_audit,theta_adapter}.py`、`data/references/fingerprints.json`、`web/` の Stage 2 進捗、`tests/`、`TEST.py`、`scripts/`、`docs/PHASE-07-runtime-and-precision.md`、`pyproject.toml`、`CHANGELOG.md`。
   - **触らない**: 実検体、重みの実行、Theta の自動ダウンロード、FiveM / QNEAT3。
4. **完了条件**: 下記 4 領域が仕様どおり。`PROBE-15` / `PROBE-16`、`tests/test_v08_precision_and_stage2.py`、ユーザーストーリー `DNA-013` / `DNA-014`、版 `0.8.0`。
5. **テスト**: `python TEST.py`（PROBE-01〜16）、`python -m pytest -q tests/test_v08_precision_and_stage2.py tests/test_dna_lineage.py`。
6. **優先順位**: 安全性（非実行・原本不変・自動 DL なし）> 判定の正確さ > 低メモリ > 速度。

## 開発 Plan（01〜06）

### 01 要件整理（Architect）

- Stage 1（同期 `/api/analyze`・`/api/compare`）は Theta 重みをロードしない。ゲートが使える safetensors は `theta.status=ready` で待つ。
- Stage 2（`deep_verify` / `stage2_full`）だけ 128D 近傍照合と全量 blake2b を行い、進捗とキャンセルを返す。
- `structure_anomaly`（破損 `.gguf.part` を含む）では DNA の構造類似フォールバックをしない。
- 第2シャード単体は第1シャードから `general.architecture` と量子化構成を補完する。
- `strata-dflash2-q1` は追加層ではなく草案モジュールとして分類する。

### 02 実装計画（Architect）

| 領域 | 主な実装 |
|---|---|
| Theta ランタイム | `theta_adapter.py` — Stage 1 は `ready`、Stage 2 で `population.parquet` 近傍。GGUF は `skipped` |
| 基準指紋 | `data/references/fingerprints.json` の `qwen4/UD-Q4_K_XL`（arch `qwen4exp`） |
| Stage 2 進捗 | `compare.py` の `on_progress` / `cancel_check`、`jobs.py` の `cancelled` |
| 精度 | `pipeline.py` / `dna_diff.py` / `security_audit.py` — DNA 中止、シャード補完、dflash |

### 03 コーディング（Builder: `grok-4.7-high`）

1. DNA 中止とシャード補完、dflash 分類（解析経路）。
2. `compare_models(..., mode="stage2_full", on_progress=, cancel_check=)` とジョブキャンセル。
3. Theta: GGUF はゲート可用時 `skipped`、不可時 `unavailable`。safetensors かつ `deep_verify=False` は `ready`。Stage 2 で 128D 照合。
4. 設定 UI の文面を `scripts/build_exe.py` の `models/README.txt` テンプレートへ同期。自動ダウンロードはしない。

### 04 テスト（Builder）

- `PROBE-15`: `GET /api/settings/theta` が 200 で `theta-200M` / `theta-1B` / `theta-3B`。`GET /api/diagnose` の `gates.C2.runtime_state` は `missing` / `incomplete` / `staged_no_runtime` / `running`。
- `PROBE-16`: 破損 `.gguf.part` は `structure_anomaly` かつ `method_summary=aborted_structure_anomaly`。Stage 2 は進捗コールバックと `analysis_stage=stage2_full`。
- `tests/test_v08_precision_and_stage2.py`: 切り詰めテンソル、第2シャード補完、dflash、`InterruptedError`、ジョブ `cancelled`、Theta `ready` / `skipped`。

### 05 レビュー（Architect / Reviewer: `claude-opus-5-5-high`）

- 構造異常のあと `quant_structure` で近縁％を出していないか。
- Stage 1 が `wsl-theta` の重みを載せていないか。キャンセルが `completed` に上書きされないか。
- 原本不変（`GuardedHandle`）と非実行を緩めていないか。

### 06 資産化

- 本ファイル、`docs/00-index.md`、`CHANGELOG.md`、`pyproject.toml` `0.8.0`。
- ユーザーストーリー `DNA-004`（サイドバー `v0.8.0`）、`DNA-013`、`DNA-014`。
- `scripts/build_exe.py` の配置案内に、サイドバー「⚙ 設定」からの選択・ダウンロード・削除（自動ダウンロードなし）を残す。手動のディレクトリ配置と Tier 1 注記は維持。

## 対象 4 領域

### 1. Theta ランタイム

| 条件 | `theta.status` |
|---|---|
| ゲート不可 | `unavailable` |
| GGUF かつゲート可 | `skipped`（Tier 1 静的のまま） |
| safetensors かつ Stage 1（`deep_verify=False`） | `ready`（重み未ロード） |
| safetensors かつ Stage 2 | `population.parquet` の 128D 近傍を照合 |

`runtime_state` は `missing` / `incomplete` / `staged_no_runtime` / `running`。モデル取得は設定画面の明示操作だけ。

### 2. 基準指紋 `qwen4/UD-Q4_K_XL`

`fingerprints.json` の照合アンカー。arch は `qwen4exp`。テンソルハッシュが空でも量子化構成・サイズで `quant_structure` 候補に残し、exact hash 一致とは混ぜない。

### 3. Stage 2 進捗とキャンセル

- `compare_models(..., mode="stage2_full", on_progress=..., cancel_check=...)` は進捗を 1 回以上渡す。
- `cancel_check()` が True のとき `InterruptedError`。
- `start_deep_compare` をキャンセルするとジョブ `status` は `cancelled`。完走時の `analysis_stage` は `stage2_full`。

### 4. 判定精度

| 入力 | 結果 |
|---|---|
| ヘッダは妥当でテンソルが切れた GGUF / 破損 `.gguf.part` | `security_assessment=structure_anomaly`、`dna_lineage.primary_match is None`、`method_summary=aborted_structure_anomaly` |
| `m-00002-of-00002.gguf`（arch なし）と隣の `m-00001-of-00002.gguf`（`general.architecture=qwen4exp`） | `metadata.architecture=qwen4exp`、`metadata.shard_role=secondary_shard`。量子化構成は第1シャードから補完 |
| safetensors `__metadata__.format=strata-dflash2-q1` と `fc.weight` / `candidate_selector.hidden_projection.weight` / `layers.0.self_attn.k_proj.weight` | `added_layers_status=clean`、`method_summary=draft_module`、`primary_match` は `draft/` で始まる |

## 完了条件

- 4 領域の表が `TEST.py` と `tests/test_v08_precision_and_stage2.py` で固定されている。
- サイドバー版表示は `v0.8.0`。設定カタログは 3 バリアント。
- 非実行・原本不変・Theta 自動ダウンロード禁止は v0.7 のまま。

## 関連

- [PHASE-06-progressive-and-accuracy.md](./PHASE-06-progressive-and-accuracy.md) — Stage 0/1/2 とジョブ API
- [02-data-contracts.md](./02-data-contracts.md) — JSON 契約
- [01-architecture.md](./01-architecture.md) — 非実行境界

## 7. v0.8.1 追補（実機 Theta 接続・同時実行ガード・EXE 橋渡し）

**状態**: 完了 (v0.8.1)

- Stage 2 は同時 1 本。`queued` / `running` が既にあると `JobBusyError`。`POST /api/jobs/deep-analyze` と `deep-compare` は HTTP 409 と日本語 `detail` を返す。キャンセルまたは完了後に再実行できる。
- safetensors の Stage 2 は Theta へ `on_progress` と `cancel_check` を渡す。キャンセル時は `InterruptedError` を握り潰さない。
- `transformers v5` はオフライン直ロード。未登録テンソルはゼロ LAPE に落とす。重みの実行と Theta の自動ダウンロードはしない。
- 単独 EXE は torch / theta / pyarrow を同梱しない。`model_genome/theta/worker.py` だけを渡し、外部 Python が Theta を実行する。
- Theta ドロワーは `theta.status=ready`、fixture 以外、パス入力ありのとき「Stage 2 で Theta 128D 照合を実行」を出す。
- 確認: `PROBE-17`、`tests/test_v08_precision_and_stage2.py`、ユーザーストーリー `DNA-015`。サイドバー版は `v0.8.1`。
