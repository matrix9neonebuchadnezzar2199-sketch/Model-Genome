# PHASE 00 — 基盤・非実行ガード・設計ボード（完了済: v0.1.0–v0.3.0）

## ステータス
**COMPLETED**（`v0.1.0` → `v0.2.0` → `v0.3.0`）

## 実装済み成果物
- **非実行ガード (`model_genome/guard/`)**:
  - `file_guard.py`: 読み取り専用 `mmap`＋前後 SHA-256・サイズ・mtime 不変保証
  - `pickle_scan.py`: `pickletools` 静的オペコードスキャン（危険 `GLOBAL`/`REDUCE` 検知）
  - `safetensors_scan.py`: JSON ヘッダサイズ上限・オフセット境界・重複検査
  - `jinja_scan.py`: `chat_template` 構文異常・危険ディレクティブ検査
- **パーサ・基本スキャン (`model_genome/parsers/`, `model_genome/scan/`)**:
  - `gguf_reader.py`: GGUF v2/v3 ヘッダ・メタデータ・テンソル表・`blake2b` ハッシュ
  - `dna_diff.py`: Strata 由来 12 モデル基準指紋 (`data/references/fingerprints.json`) による DNA 鑑定 Top-5 ％・組成バー
  - `patch_probes.py`: 拒否方向射影・LM Head 語彙抑制の基本検知
  - `expert_genre.py` / `security_audit.py`: 6 ジャンル親和性・5 カテゴリセキュリティ検査の初版
  - `theta_adapter.py`: Gate C2 fail-closed 診断
- **設計ボード (`docs/`)**:
  - `docs/mockup.html`（Qwen3.8FN 3 シナリオ＋高度エキスパート＋セキュリティ検査）
  - `docs/domain-model.json` / `docs/design-board.html`
- **検証基盤**:
  - `TEST.py`（PROBE-01〜07）、`tests/`（7 passed）、`scripts/run-user-story-tests.py`（DNA-001〜007）
