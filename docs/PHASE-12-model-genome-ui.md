# Phase 12 — Model-Genome v1.1.0 UI

- 表示ブランド **Model-Genome**（パッケージ `model_genome`・ディレクトリ `LLM-DNA` は互換維持）
- 概要トップ: 2D SVG 構成図（`web/schematic.js`）— 静的 `flow` / `experts` / `layer_deltas` / `security_inspection` のみ
- Dark / Light サーフェス階層トークン（`web/styles.css`）
- JP / EN 切替（`web/i18n.js`、`localStorage` キー `mg_lang`）
- EXE 名 `dist/Model-Genome.exe`、CLI エイリアス `model-genome`