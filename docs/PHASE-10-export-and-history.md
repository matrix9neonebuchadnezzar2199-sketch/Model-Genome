# Phase 10 — レポート出力と履歴（v0.9.2）

- `report_export.py`（自己完結 HTML・全フィールド `html.escape`）
- `history.py`（最大 50 件 FIFO、`/api/history/*`、解析・比較の自動記録）
- CLI `--out-json` / `--out-html`、概要ビューのダウンロード・履歴 UI
- 検証: `tests/test_v10_enroll_export_history.py`、`PROBE-21`、`DNA-017` / `DNA-018`