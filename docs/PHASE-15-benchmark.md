# Phase 15 — 合成オフラインベンチ（v1.4.0 WS）

**状態**: **手元実装済み**。**数値正本は `docs/benchmark/report.md` のみ**（本書は件数を固定しない）。

## 目的

`scripts/benchmark.py` が `data/benchmark/manifest.json` の **check_key 単位**で in-process `analyze_path` / compare を実行し、混同行列・precision/recall/FPR/FNR・Wilson 95% CI・`elapsed_sec`・`peak_python_mib`（tracemalloc）を JSON 出力する。

- **abstention**（`expect_abstain` または `unavailable`/`not_applicable`/`not_checked`）は TP/TN に入れない。
- **本番精度の証明ではない**（`report.md` 冒頭免責と同じ）。

## ファイル

| パス | 役割 |
|---|---|
| `data/benchmark/fixtures.json` | 合成レシピ（凍結） |
| `data/benchmark/manifest.json` | 正解ラベル（凍結。メトリクス追い込みのための事後改変禁止） |
| `scripts/benchmark.py` | CLI |
| `scripts/benchmark_lib/` | runner・metrics・fixture 物化（**wheel 非同梱**） |
| `docs/benchmark/report.md` | 人間向けサマリ正本 |
| `docs/benchmark/run-1.json` / `run-2.json` | 決定性用連続実行例 |

fixture は実行ごとに temp へ物化。**パスは再現ハッシュに含めない**（`data/benchmark/README.md`）。

## check_key 例

`supply_chain:jinja`、`scope:pickle_zip`、`security:file_guard` など（`benchmark_lib/keys.py`）。Phase 14 の `area` / 9 行 `id` と文字列整合。

## 実行

```text
python scripts/benchmark.py --manifest data/benchmark/manifest.json --report docs/benchmark/run.json --markdown docs/benchmark/report.md
python -m pytest -q tests/test_benchmark.py
```

オプション: `--subset`、`--fail-fast`、`--fixture-index`（manifest と同ディレクトリのみ）。

**`--http` はない**（in-process のみ）。

## メトリクス

- 分母 0 → precision/recall 等は JSON で `null` / `undefined` 扱い（`metrics.py`）。
- `reproducible_metrics_sha256`・`ground_truth_hash` は各 JSON レポート内。連続 2 回一致は `tests/test_benchmark.py` と `docs/benchmark/README.md` 手順。

## コホート（意味）

`supply_signal_rows_1_8`、`template_comparison`、`incomplete_scope`、`benign_challenge` 等。マルウェア検出の代弁ではない（`report.md` の cohort 注記）。

## 外部独立検証（延期 IV-2）

1. 別 cohort のラベルを **実行前に固定**（ハッシュ記録）。
2. 実ファイルは同意済み lab のみ。ラベル担当と実行担当を分離（ブラインド）。
3. 同じ `benchmark_lib.metrics` でレポート生成し、`docs/benchmark/` とは別パスに保存。
4. 本番 KPI として ROADMAP／README に数値を昇格しない。

## 検証

`test_benchmark_metrics_shape_and_determinism`、subset abstain ケース。

## 参照

- [docs/benchmark/report.md](./benchmark/report.md) · [data/benchmark/README.md](../data/benchmark/README.md) · [ROADMAP.md](./ROADMAP.md)