# Phase 16 — 比較サンプリングと Theta 評価（v1.4.0 WS）

**状態**: **手元実装済み**。**未公開リリース**。

## 目的

- `ModelCompareResult.weight_comparison` — 境界付き dequant コサイン（**byte identity は従来 blake2b が正**）。無検閲／provenance **断定なし**。
- `ThetaPanel.sampling` — Theta 読み込みの実測 caps（推論精度ではない）。
- `scripts/evaluate_theta.py` — 既生成 neighbors JSONL の top-k 精度（ラベル無しは `status: unknown`）。

## `weight_comparison`（`scan/weight_comparison.py`）

| 定数 | 値 |
|---|---|
| `WEIGHT_CMP_MAX_TENSORS` | 48 |
| `WEIGHT_CMP_MAX_BYTES` | 64 MiB |
| `WEIGHT_CMP_MAX_ELEMS` | 256（テンソルあたり論理 prefix） |

- **GGUF のみ**有効。他形式は `not_applicable_weight_comparison`。
- 型不一致ペアは cosine スキップ、`cross_quantization=true`、`mean_cosine` は null 可。
- 形状不一致・dequant 不可・bytes 予算超過は `state=partial` と `reasons`。

`compare.py` が組み立て；UI は `renderWeightComparisonBlock`（既存比較ビュー内）。

## `ThetaPanel.sampling`（`model_genome/theta/worker.py`）

```json
{
  "sampled_tensors": 12,
  "sampled_bytes": 1048576,
  "total_tensors": 400,
  "limits": { "max_tensors": 64, "max_bytes": 67108864 },
  "missing": ["layer.90.weight"]
}
```

- 上限は **cap 定数**（`_MAX_THETA_TENSORS` / `_MAX_THETA_BYTES`）。試行無し時は `sampling` 空（legacy）。
- safetensors を `safe_open` で読むが **forward なし**。float のみ cap 内コピー。
- HTML: `report_export.py` Theta sampling 節。

## `evaluate_theta.py`

- `--predictions` JSONL 必須。`--labels` 省略で metrics unknown。
- `true_model_id` が `unknown` の行は分母除外。
- `sampling` 統計と混同しない旨を JSON `note` に記載。

## 残盲点

- コサインは先頭サンプル列のみ。全重み一致の保証ではない。
- cross-quant は意図的スキップ（誤一致を numeric で示さない）。
- Theta 精度は labeled オフライン評価のみ。本番近縁判定の校正は IV 対象。

## 検証

```text
python -m pytest -q tests/test_weight_comparison.py tests/test_evaluate_theta.py tests/test_compare_and_deep.py
node tests/js/scope_harness.js
```

## 参照

- [02-data-contracts.md §9–§10](./02-data-contracts.md)