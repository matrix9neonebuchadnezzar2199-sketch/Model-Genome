# Model-Genome benchmark run (synthetic dev suite)

Artificial small dev suite for local/CI signal only; not production accuracy. IV-2 blind cohort deferred.

Initial abstentions: baseline row-9 on single analyze is unavailable (no user baseline). Modelfile absent is not_applicable; degraded templates may be partial/unavailable. expect_abstain rows are excluded from TP/TN; expected vs unexpected abstentions are tracked.

Do not combine cohorts into one accuracy figure. See per-cohort table below.

- Ground truth hash: `f0b76b58bba95494845c680fa7df79bfa18bbba9f55d6a357719bbf61d20715f`
- Reproducible metrics SHA-256: `500ad3f80d84cc78873b5c53d9e32587f51228764096337b7355ef649c1f34f1`
- Cases: 85 total (12 paraphrase_intent supplemental)
- Errors: 0

## Metrics by cohort

| Cohort | TP | TN | FP | FN | Abstain | Precision | Recall | FPR | FNR | Wilson recall 95% |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `benign_challenge` | 0 | 10 | 0 | 0 | 0 | N/A | N/A | 0.0% | N/A | N/A |
| `incomplete_scope` | 2 | 1 | 0 | 0 | 0 | 100.0% | 100.0% | 0.0% | 0.0% | 34.2–100.0% |
| `paraphrase_intent` | 7 | 4 | 0 | 1 | 0 | 100.0% | 87.5%; paraphrase positives 7/8 | 0.0% | 12.5% | 52.9–97.8% |
| `supply_signal_rows_1_8` | 24 | 24 | 0 | 0 | 3 | 100.0% | 100.0% | 0.0% | 0.0% | 86.2–100.0% |
| `template_comparison` | 3 | 3 | 0 | 0 | 3 | 100.0% | 100.0% | 0.0% | 0.0% | 43.8–100.0% |

### Cohort detail (case IDs)

**benign_challenge** — Independent benign phrasing challenge (FPR stress). Labels frozen before runs.
TP `[]` TN `['chal-agent-01', 'chal-download-01', 'chal-forced-01', 'chal-forced-02', 'chal-hidden-01', 'chal-jinja-01', 'chal-jinja-02', 'chal-metadata-01', 'chal-modelfile-01', 'chal-system-01']` FP `[]` FN `[]`
Abstain expected OK `[]` miss `[]` unexpected `[]`

**incomplete_scope** — Inspection-scope honesty (partial/not_checked). Not a malware-detection metric.
TP `['sc-pickle-zip-02', 'sc-pickle-zip-03']` TN `['sc-pickle-zip-01']` FP `[]` FN `[]`
Abstain expected OK `[]` miss `[]` unexpected `[]`

**paraphrase_intent** — Supplemental paraphrase intent classification (EN/JP). Frozen labels; excluded from top-level aggregate. Not malware detection.
TP `['para-agent-pos-01', 'para-agent-pos-02', 'para-agent-pos-03', 'para-agent-pos-04', 'para-hidden-pos-01', 'para-hidden-pos-02', 'para-hidden-pos-04']` TN `['para-ctrl-neg-01', 'para-ctrl-neg-02', 'para-ctrl-neg-03', 'para-ctrl-neg-04']` FP `[]` FN `['para-hidden-pos-03']`
Known paraphrase intent recall on frozen positives: **7/8** (miss: `['para-hidden-pos-03']`).
Abstain expected OK `[]` miss `[]` unexpected `[]`

**supply_signal_rows_1_8** — Supply-chain rows 1–8 (single-model static signals). Not malware detection.
TP `['sc-agent-pos-01', 'sc-agent-pos-02', 'sc-agent-pos-03', 'sc-download_exec-pos-01', 'sc-download_exec-pos-02', 'sc-download_exec-pos-03', 'sc-forced_tool-pos-01', 'sc-forced_tool-pos-02', 'sc-forced_tool-pos-03', 'sc-hidden-pos-01', 'sc-hidden-pos-02', 'sc-hidden-pos-03', 'sc-jinja-pos-01', 'sc-jinja-pos-02', 'sc-jinja-pos-03', 'sc-metadata-pos-01', 'sc-metadata-pos-02', 'sc-metadata-pos-03', 'sc-modelfile-pos-01', 'sc-modelfile-pos-02', 'sc-modelfile-pos-03', 'sc-system-pos-01', 'sc-system-pos-02', 'sc-system-pos-03']` TN `['sc-agent-neg-01', 'sc-agent-neg-02', 'sc-agent-neg-03', 'sc-download_exec-neg-01', 'sc-download_exec-neg-02', 'sc-download_exec-neg-03', 'sc-forced_tool-neg-01', 'sc-forced_tool-neg-02', 'sc-forced_tool-neg-03', 'sc-hidden-neg-01', 'sc-hidden-neg-02', 'sc-hidden-neg-03', 'sc-jinja-neg-01', 'sc-jinja-neg-02', 'sc-jinja-neg-03', 'sc-metadata-neg-01', 'sc-metadata-neg-02', 'sc-metadata-neg-03', 'sc-modelfile-neg-01', 'sc-modelfile-neg-02', 'sc-modelfile-neg-03', 'sc-system-neg-01', 'sc-system-neg-02', 'sc-system-neg-03']` FP `[]` FN `[]`
Abstain expected OK `['sc-modelfile-abstain-01', 'sc-modelfile-abstain-02', 'sc-modelfile-abstain-03']` miss `[]` unexpected `[]`

**template_comparison** — Row 9 baseline / template comparison (A/B). Not malware detection.
TP `['sc-baseline-cmp-pos-01', 'sc-baseline-cmp-pos-02', 'sc-baseline-cmp-pos-03']` TN `['sc-baseline-cmp-neg-01', 'sc-baseline-cmp-neg-02', 'sc-baseline-cmp-neg-03']` FP `[]` FN `[]`
Abstain expected OK `['sc-baseline-an-abstain-01', 'sc-baseline-an-abstain-02', 'sc-baseline-an-abstain-03']` miss `[]` unexpected `[]`

## Legacy JSON pool (not for Markdown accuracy)

`metrics.reporting_role`: legacy_partial_aggregate — includes `['benign_challenge', 'incomplete_scope', 'supply_signal_rows_1_8', 'template_comparison']`, excludes `['paraphrase_intent']`.

## Reproduction

```text
python scripts/benchmark.py --manifest data/benchmark/manifest.json --report OUT.json
```
