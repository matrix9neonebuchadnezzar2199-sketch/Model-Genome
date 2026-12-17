# Benchmark fixtures (Phase 15)

Synthetic **offline** artifacts only. No real model weights, no network fetch, no executable attack payloads.

## Files

| File | Role |
|---|---|
| `fixtures.json` | Frozen fixture recipes (`kind`, templates, sidecars) |
| `manifest.json` | Frozen ground truth: `case_id` × `check_key` × `label` / `expect_abstain` |

Ground truth was fixed **before** scoring runs. Do not edit labels to chase metrics.

## Materialize (implicit)

`scripts/benchmark.py` materializes fixtures into a temp directory per run. Paths are not part of reproducible hashes.

## Regenerate manifest rows (structure only)

If you add fixtures, extend `fixtures.json` then append cases to `manifest.json` with new `case_id` values. Optional helper: `data/benchmark/_gen_manifest.py` (same schema as the shipped manifest).

## Run

```text
python scripts/benchmark.py --manifest data/benchmark/manifest.json --report docs/benchmark/run.json --markdown docs/benchmark/run.md
python -m pytest -q tests/test_benchmark.py
```

Numerical results live under `docs/benchmark/` only (not in this README).

GGUF fixtures use merged `metadata` + `chat_template`, one valid Q8_0 tensor (type 8), and a post-write bounds/structure check.