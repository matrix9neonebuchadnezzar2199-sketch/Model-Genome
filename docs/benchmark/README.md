# Benchmark results (synthetic dev suite)

**Not production accuracy.** IV-2 blind cohort is deferred.

| Artifact | Description |
|---|---|
| [run-1.json](./run-1.json) | First consecutive run (full JSON report) |
| [run-2.json](./run-2.json) | Second consecutive run (determinism check) |
| [report.md](./report.md) | Per-cohort Markdown (no pooled accuracy headline) |

**85 cases** total (`metrics.included_cohorts` pool: 73; **12** `paraphrase_intent` supplemental). Reproducible metrics hash: `reproducible_metrics_sha256` in `run-1.json` / `run-2.json` (must match).

## Reproduce

```text
python scripts/benchmark.py --manifest data/benchmark/manifest.json --report docs/benchmark/run-1.json --markdown docs/benchmark/report.md
python scripts/benchmark.py --manifest data/benchmark/manifest.json --report docs/benchmark/run-2.json
```

Ground truth hash covers **manifest cases and full fixture JSON text** (`ground_truth_hash` in reports).

Harness code lives under `scripts/benchmark_lib/` (not `model_genome`). To keep wheels lean without editing `pyproject.toml` yet, ensure `model_genome/benchmark/` stays absent; optional later: `[tool.hatch.build.targets.wheel] packages = ["model_genome"]` only (already the case) or explicit exclude.