# Phase 08 — 量子化行デコードと実機プローブ（v0.9.0）

- `read_tensor_slice` / `dequant`（Q4_0・Q4_K・Q6_K）/ `read_matrix_rows|columns`
- `vocab_probe.build_token_centroid`、MoE `affinity_method`、埋め込み差分拒否方向と JA 語彙プローブ
- 検証: `tests/test_v09_dequant_vocab_probes.py`、`PROBE-18` / `PROBE-19`