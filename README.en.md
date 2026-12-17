<div align="center">

<img src="docs/assets/banner.svg" alt="Model-Genome Banner" width="100%" />

<br />

<p>
  <a href="README.md"><strong>🇯🇵 日本語</strong></a> &nbsp;｜&nbsp; <strong>🇺🇸 English (this page)</strong>
</p>

<p>
  <a href="CHANGELOG.md">v1.4.1</a> · Python 3.11+ · <a href="LICENSE">MIT</a> (this repo only; weights keep their own terms)
</p>

</div>

---

**Model-Genome** statically inspects local LLM **weights**, metadata, and co-located config (`GGUF`, `safetensors` / LoRA; `.pt` / `.bin` get **pickle opcode audit only**). **No inference**, no `pickle.load` / unsafe `torch.load`, no Jinja render/`eval`. Files stay read-only; SHA-256 is checked before and after inspection.

Training provenance, vendor-official template match, runtime safety, and absence of malware are outside what static heuristics can guarantee.

Repository: `https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome.git`

Version: [`pyproject.toml`](pyproject.toml) (**1.4.1**).

---

## Synthetic benchmark (latest report summary)

From [`docs/benchmark/report.md`](docs/benchmark/report.md) — **synthetic dev fixtures only**, not real-world detection. Re-run to refresh numbers.

| Cohort | Summary |
|--------|---------|
| **`paraphrase_intent`** (excluded from top-level aggregate) | **7/8** positive labels detected, **4/4** controls correct, **1 miss** (`para-hidden-pos-03`). Recall 0.875; Wilson 95% CI **≈ 52.9%–97.8%** |
| **`supply_signal_rows_1_8`** | Rows 1–8 static signals (separate cohort) |
| **`template_comparison`** | Row 9 template SHA on compare |
| **`benign_challenge`** | Benign phrasing FPR stress (separate cohort) |

Reproduce: `python scripts/benchmark.py --manifest data/benchmark/manifest.json --report <OUT.json>` — treat **report.md** as source of truth.

---

## Supply-chain nine checks (with limits)

Shown in UI **Security** and `supply_chain` in JSON/HTML. Five weight categories are separate; `reconcile_with_security` may align rows with the legacy guard (not a “10th” product check).

Sidecars: **256 KiB per file**, same directory only — **not proven** to match the checkpoint.

| # | Item | What we scan | Limits |
|---:|---|---|---|
| 1 | **GGUF metadata (KV)** | Selected weights. Evidence splits `metadata_key` (risky names) vs `metadata_url` (HTTP/FTP in non-whitelisted fields, including distribution URLs) | Legacy `metadata_risk` in saved reports — re-analyze on 1.4.1+. Not legal proof of tampering |
| 2 | **`chat_template` (Jinja)** | GGUF + `tokenizer_config.json` | `Environment.parse` + AST (**no render/eval**); regex fallback on failure |
| 3 | **Hidden instructions** | Same templates | Paraphrase / multilingual gaps (1 miss in paraphrase cohort) |
| 4 | **Fake system prompts** | Templates / Modelfile `SYSTEM` | Heuristic only |
| 5 | **Download / execute directives** | Templates / Modelfile | No network verification |
| 6 | **Forced tool / function** | Template text | No runtime tool observation |
| 7 | **Agent / privilege hints** | Templates / Modelfile | Heuristic only |
| 8 | **Co-located `Modelfile`** | One file in parent dir | `not_applicable` if missing |
| 9 | **Template compare (A vs B)** | Compare only; SHA-256 + line deltas (max 6) | Modelfile not compared; N/A on single analyze |

**Two-model compare:** A = trusted, B = suspect; rows 1–8 target **B only**.

---

## Capability and limits (whole product)

| Area | In scope | Not claimed |
|------|----------|-------------|
| **Stages 0/1/2** | Header triage → sampled static → async full `blake2b`; Theta on safetensors Stage 2 | Full read of every byte on every run |
| **DNA / lineage** | `blake2b`, quant geometry, optional Theta 128D | Cryptographic **provenance** |
| **Five weight categories** | Static abliteration hints, added layers/patches | Runtime refusal behavior |
| **MoE** | Static gate/vocab layout | Live expert firing rates |
| **GGUF compare** | Fingerprints; `weight_comparison` = bounded **numeric prefix** on same shape | Full equality without byte reads |
| **Pickle / ZIP** | Opcode audit with caps → `partial` | Deserialization |
| **`inspection_scope`** | Per-area honesty on reports | Hiding unscanned regions |
| **Theta accuracy** | `ThetaPanel.sampling` disclosure | Top-k **`unknown`** without labels ([`scripts/evaluate_theta.py`](scripts/evaluate_theta.py)) |
| **Release metadata** | [`docs/RELEASE.md`](docs/RELEASE.md), [`SECURITY.md`](SECURITY.md) | Signed weight provenance |

---

## Supported formats

| Format | Static | Compare | Theta Stage 2 |
|--------|:------:|:-------:|:-------------:|
| `.gguf` (shards) | Yes | Fingerprints + numeric prefix; Stage 2 `blake2b` | Skipped |
| `.safetensors` / LoRA | Yes | Yes | If Theta installed |
| `.pt` / `.bin` | Pickle audit | — | — |

GGUF v2/v3; v1 rejected. Truncation → `structure_anomaly`, DNA fallback aborted.

---

## Getting started

### Install

```powershell
git clone https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome.git
cd Model-Genome
pip install -e ".[dev]"
# or: uv pip install -e ".[dev]"
```

### UI

```powershell
model-genome --serve --port 8765
```

### CLI

```powershell
model-genome --analyze "D:\models\example.gguf" --out-json report.json --out-html report.html
model-genome --compare "D:\models\trusted.gguf" "D:\models\suspect.gguf"
```

### Theta (optional Tier 2)

Tier 1 works without it. For safetensors Stage 2 128D matching:

1. `pip install wsl-theta pyarrow`
2. Sidebar **⚙ Settings** → pick `theta-200M` / **`theta-1B`** / `theta-3B` → **explicit download** only
3. Offline layout under `models/theta-1B/` (`model.safetensors`, LAPE, `population.parquet` from [theta-embeddings](https://huggingface.co/datasets/weightspacelabs/theta-embeddings))
4. Run **Stage 2** from the drawer after analyzing a `.safetensors` file

Portable EXE: `python scripts/build_exe.py` → `dist/Model-Genome.exe`; host Python + `LLM_DNA_THETA_PYTHON` / `wsl-theta` for bridge.

**Shutdown:** WebView2 window close exits the app; with `--browser`, use **Shutdown** or Ctrl+C (tab close does not stop the server).

---

## Environment variables

| Variable | Purpose |
|----------|---------|
| `LLM_DNA_MODELS_DIR` | Models / Theta root |
| `LLM_DNA_THETA_CACHE` | Preferred Theta path |
| `LLM_DNA_THETA_PYTHON` | External Python for frozen EXE |
| `MODEL_GENOME_DIALOG_DIR` | File-picker default |

Mutating APIs need `X-Model-Genome-Request: 1`. Default inspection is offline; network = opt-in Theta download only.

---

## Verification (local)

```powershell
python -m pytest -q
python TEST.py
python scripts/run-user-story-tests.py
node --check web/i18n.js
node --check web/schematic.js
node --check web/app.js
node tests/js/poll_job_harness.js
node tests/js/supply_chain_harness.js
```

When regenerated: [`docs/user-stories/summary.md`](docs/user-stories/summary.md).

---

## Further documentation

| Topic | Link |
|-------|------|
| Index | [`docs/00-index.md`](docs/00-index.md) |
| Architecture / Stages | [`docs/01-architecture.md`](docs/01-architecture.md) |
| API contracts | [`docs/02-data-contracts.md`](docs/02-data-contracts.md) |
| Supply chain Phase 13 | [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md) |
| Roadmap | [`docs/ROADMAP.md`](docs/ROADMAP.md) |
| Changelog | [`CHANGELOG.md`](CHANGELOG.md) |
| Benchmark report | [`docs/benchmark/report.md`](docs/benchmark/report.md) |
| Release / security | [`docs/RELEASE.md`](docs/RELEASE.md) · [`SECURITY.md`](SECURITY.md) |
| **Weight Space Labs — Theta** | [Blog](https://weightspacelabs.ai/theta/) · [GitHub](https://github.com/weightspacelabs/theta) · [PyPI](https://pypi.org/project/wsl-theta/) · [HF collection](https://huggingface.co/collections/weightspacelabs/theta) · [200M](https://huggingface.co/weightspacelabs/theta-200M) / [1B](https://huggingface.co/weightspacelabs/theta-1B) / [3B](https://huggingface.co/weightspacelabs/theta-3B) |

Tier 2 uses Theta artifacts under their respective licenses.