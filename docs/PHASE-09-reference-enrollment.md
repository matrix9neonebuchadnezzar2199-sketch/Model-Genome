# Phase 09 — 基準指紋登録（v0.9.1）

- `model_genome/references/store.py`、`.llm-dna-references.json` 原子的書込
- CLI `--enroll`、`GET/POST/DELETE /api/references/*`、DNA ビュー登録 UI
- 内蔵 `fingerprints.json` にオープンファミリー構造スキーマ拡充
- 検証: `tests/test_v10_enroll_export_history.py`、`PROBE-20`、`DNA-016` / `DNA-019`