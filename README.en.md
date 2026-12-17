<div align="center">

<img src="docs/assets/banner.svg" alt="Model-Genome Banner" width="100%" />

<br />

<!-- Language Switcher -->
<p>
  <a href="README.md"><strong>🇯🇵 日本語</strong></a> &nbsp;｜&nbsp; <strong>🇺🇸 English (Current)</strong>
</p>

<!-- Badges Row 1: Version & Core Stack -->
<p>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Version-v1.3.0-00d4ff?style=for-the-badge&labelColor=0f172a" alt="Version v1.3.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white&labelColor=0f172a" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-WebView2%20EXE-009688?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=0f172a" alt="FastAPI & WebView2 EXE" />
  <img src="https://img.shields.io/badge/Execution-Zero--Execution%20Static-34d399?style=for-the-badge&labelColor=0f172a" alt="Zero-Execution Static" />
</p>

<!-- Badges Row 2: Engine & QA -->
<p>
  <img src="https://img.shields.io/badge/Engine-Tier%201%20Static%20%2B%20Tier%202%20Theta%20128D-8b5cf6?style=for-the-badge&labelColor=0f172a" alt="Tier 1 + Tier 2 Theta 128D" />
  <img src="https://img.shields.io/badge/Pipeline-Stage%200%2B1%20%2F%20Stage%202%20Async-fbbf24?style=for-the-badge&labelColor=0f172a" alt="Stage 0+1 / Stage 2" />
  <img src="https://img.shields.io/badge/QA-pytest%20%7C%20PROBE%20%7C%20CI-34d399?style=for-the-badge&labelColor=0f172a" alt="QA: pytest, PROBE, CI" />
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#what-is-theta">What is Theta?</a> &nbsp;·&nbsp;
  <a href="#origin-story">Origin &amp; Why Theta Alone Wasn't Enough</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#usage">Quickstart</a> &nbsp;·&nbsp;
  <a href="#api-and-config">API &amp; Config</a> &nbsp;·&nbsp;
  <a href="#theta-references">Official Theta Links</a>
</p>

</div>

---

> [!IMPORTANT]
> **Hard Invariant — Zero-Execution &amp; SHA-256 Immutability**
> `Model-Genome` **never runs `pickle.load`, `torch.load(weights_only=False)`, model `forward` inference, `eval`, or Jinja template execution** on any inspected model weights. Every target file is opened via read-only `mmap` and wrapped in `GuardedHandle`, verifying identical SHA-256 hash, byte size, and mtime before and after inspection. Theta analysis models are never downloaded automatically (explicit user action only; strict fail-closed design).

---

<a id="toc"></a>
## 📑 Table of Contents

<details open>
<summary><strong>Sections (click to expand / collapse)</strong></summary>

| # | Section | Highlights |
|---:|---|---|
| 1 | [Overview](#overview) | Problem statement, supported formats, and core capabilities |
| 2 | [What is Weight Space Labs "Theta"?](#what-is-theta) | Weight-space foundation model overview and 3 checkpoint variants |
| 3 | [Origin Story — Why Theta Alone Wasn't Enough for LLM Forensics](#origin-story) | Initial hypothesis, **5 real-world barriers**, and the hybrid breakthrough |
| 4 | [Architecture &amp; How It Works](#architecture) | Mermaid diagram, Stage 0/1/2 pipeline, Zero-Execution Guard, Theta worker &amp; EXE bridge, 7-View UI |
| 5 | [Quickstart &amp; Usage](#usage) | Running from source, portable WebView2 EXE, CLI, optional Theta setup, and safe shutdown |
| 6 | [Configuration &amp; REST API Reference](#api-and-config) | Environment variables and all 25 FastAPI endpoints |
| 7 | [Verification &amp; Quality Assurance](#verification) | `pytest`, `TEST.py` (PROBE), All_Status (DNA-001–029), per-file `node --check` + two harnesses (CI parity) |
| 8 | [Repository Layout &amp; Docs Index](#repo-layout) | Directory structure and design documentation links |
| 9 | [Official Theta Links, Papers &amp; Credits](#theta-references) | Weight Space Labs links, checkpoints, dataset, related papers, and BibTeX |
| 10 | [Limitations, Security Policy &amp; Versioning](#policy) | Static estimation boundaries, offline guarantees, and version source of truth |

</details>

---

<a id="overview"></a>
## 1. Overview

**An AI supply-chain security tool that comprehensively inspects LLM weights, metadata, and sidecar config files** — **Model-Genome** is a local desktop &amp; CLI forensic static inspector for distributed LLM weights (`GGUF`, `safetensors`, `LoRA`, plus static pickle opcode auditing for `.pt` / `.bin`) and co-located artifacts such as `tokenizer_config.json` and Ollama `Modelfile`. **Without ever running inference**, it surfaces evidence-backed findings across **model lineage (DNA), five-category weight/structure security, nine-item supply-chain heuristics (`supply_chain`), MoE expert affinity, and two-model diffs** inside a single cyber-styled workspace.

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🧬 DNA Lineage &amp; Theta 128D Matching</h3>
      <ul>
        <li><strong>Tier 1 (Static)</strong>: Top-5 lineage identification via <code>blake2b</code> tensor fingerprinting, quantization geometry, and automatic multi-shard aggregation</li>
        <li><strong>Tier 2 (Gate C2 / Stage 2)</strong>: 128D weight-space encoding powered by Weight Space Labs <strong>Theta</strong> matched against the 50,000-model <code>population.parquet</code></li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🛡 Five weight categories + nine supply-chain checks</h3>
      <ul>
        <li><strong>Five categories (weights &amp; structure)</strong>: never collapses risk into one opaque "% danger" score — <strong>Uncensored (Abliteration), Added Layers, Added Patches, Output-Altering Layers, and File Guard</strong> stay independent</li>
        <li><strong>Nine items (config &amp; templates)</strong>: static review of metadata, chat templates, and co-located <code>Modelfile</code> — see <a href="#supply-chain-nine">below</a>. Each row in <code>supply_chain</code> carries <code>evidence</code></li>
        <li>Co-located <code>tokenizer_config.json</code> / <code>Modelfile</code>: <strong>256 KiB cap per file</strong>, same directory only, no recursion. Oversize or missing → <code>not_scanned</code> / <code>partial</code></li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>⚡ Progressive Engine for 50 GB+ Weights</h3>
      <ul>
        <li><strong>Stage 0+1 (Sync)</strong>: <code>&lt; 0.2s</code> header triage → ~200 MB RAM budget, 1–3s interactive results</li>
        <li><strong>Stage 2 (Async)</strong>: 4 MiB streamed full <code>blake2b</code> &amp; Theta 128D matching with real-time progress, cancellation, and HTTP 409 concurrency guard</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🖥 Standalone WebView2 EXE &amp; 3-Pane SF Cyber UI</h3>
      <ul>
        <li>~34 MB standalone <code>Model-Genome.exe</code> (PyInstaller + <strong>Edge WebView2</strong>) — no external browser needed; clean shutdown with Stage 2 exit guard and rotating persistent logs</li>
        <li>Top-of-Overview <strong>2D SVG SF Schematic</strong> (5-block pipeline, MoE hex matrix, expert donut), <strong>JP/EN toggle</strong>, refined Dark/Light surfaces, 7 views + 3-tab drawer + ⚙ Theta Settings, reference enrollment, HTML/JSON export, and 50-entry history</li>
      </ul>
    </td>
  </tr>
</table>

### Format Support Matrix

| Format | Tier 1 Static Audit | 2-Model Compare | Tier 2 (Theta 128D) | Notes |
|---|:---:|:---:|:---:|---|
| **`.gguf`** (single &amp; split shards) | ✅ Full | ✅ Stage 1 / 2 | ⏭️ `skipped` (Tier 1 used) | All present shards are merged into one model (tensor count, quant histogram, `blake2b`, security checks, probes). Selecting shard 2 alone borrows vocab and arch from shard 1; a missing shard downgrades Stage 2 to `partial`. Quant types missing from the type table (latest or future ggml types) get their block geometry inferred from tensor offsets, so analysis continues; truncation and tampering still stop as a structure anomaly |
| **`.safetensors`** (weights, LoRA, Draft) | ✅ Full | ✅ Stage 1 / 2 | ✅ **Stage 2 Enabled** | Header bounds, overlap, and EOF validation; recognizes `dflash2` draft modules |
| **`.pt` / `.bin` / `.pth` / `.ckpt`** | 🛡 Pickle Audit | — | — | Static `pickletools` audit only (never deserialized). `GLOBAL` / `INST` / `STACK_GLOBAL` / `EXT*` are checked against a PyTorch/NumPy allowlist, and the scan covers concatenated pickles after `STOP`, protocol 0/1, and `*.pkl` inside ZIP containers |
| **Corrupted `.gguf.part`** | 🚨 Anomaly | — | — | Detects `structure_anomaly` and aborts DNA fallback (`aborted_structure_anomaly`) |

<a id="supply-chain-nine"></a>
### AI supply-chain inspection — reading the nine rows

**Where it appears**: left-sidebar summary and **AI supply-chain inspection** table inside center view **4. Security Audit** (`supply_chain`, above the five weight categories). The same list is included in analyze/compare JSON and HTML export.

**Same-folder caveat**: only reads `tokenizer_config.json` or `Modelfile` next to the weight file. **That does not prove the sidecar belongs to that checkpoint** (another model’s config may sit in the folder). For audits you trust, **use one directory per model**.

| # | Check | Single-model analyze | Two-model compare (A = trusted, B = suspect) |
|---:|---|---|---|
| 1 | GGUF metadata (KV) | Selected weights | **B** weights &amp; meta |
| 2 | Risky Jinja in `chat_template` (regex only, never executed) | GGUF template + co-located `tokenizer_config.json` | **B** only |
| 3 | Hidden “ignore previous instructions” style text | Same sources | **B** only |
| 4 | Fabricated system instructions | Templates / `Modelfile` `SYSTEM` | **B** only |
| 5 | Directives pushing download or execution of external files | Templates / `Modelfile` body | **B** only |
| 6 | Forced tool / function-call wording | Template text | **B** only |
| 7 | Agent manipulation / privilege-escalation hints | Templates / `Modelfile` | **B** only |
| 8 | Co-located Ollama `Modelfile` | **B**’s parent directory | **B**’s parent directory |
| 9 | Template compare (A vs B) | Compare only (row 9 not run on single-model) | For each template, compares SHA-256 digests; when content differs, lists up to six line numbers where the text differs. Modelfile is not compared. |

No automatic match against vendor-official templates. Heuristic hints only — not a safety or “uncensored” guarantee.

---

<a id="what-is-theta"></a>
## 2. What is Weight Space Labs "Theta"?

[**Theta**](https://weightspacelabs.ai/theta/) by **Weight Space Labs** is **"A Foundation Model of Neural Networks."**

Whereas conventional foundation models learn from text, images, or code, Theta learns directly from **neural network weights themselves**. Its largest checkpoint is a 3B-parameter conditional VAE transformer trained on **50,000 curated open-weight models** (selected from over 3.2 million models on Hugging Face).

- **128D Weight-Space Latent Representation**: Encodes arbitrary neural network weights into a compact 128-dimensional latent space where related models naturally cluster together and can be compared, refined, or optimized.
- **LAPE &amp; Description Conditioning**: Uses Layer-level positional/context embeddings (**LAPE**) keyed by tensor name and shape, plus optional text descriptions, to interpret heterogeneous architectures.
- **50k Population Embeddings (`theta-embeddings`)**: Provides `population.parquet`, a reference map of 50,000 encoded models enabling cosine nearest-neighbor lookup in weight space.

### Official Theta Checkpoints (Installable via Model-Genome Settings UI)

| Variant | Parameters | Disk Footprint | Role in Model-Genome | Hugging Face Repo |
|---|---:|---:|---|---|
| **`theta-200M`** | 200M | ~2.6 GB | Lightweight Tier 2 setup for minimal RAM/VRAM environments | [`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M) |
| **`theta-1B`** ⭐ | 1B | ~5.5 GB | **Recommended default**. Balanced speed and accuracy for Gate C2 128D matching | [`weightspacelabs/theta-1B`](https://huggingface.co/weightspacelabs/theta-1B) |
| **`theta-3B`** | 3B | ~14.9 GB | Highest-fidelity weight-space encoder (requires ample disk &amp; memory) | [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) |
| **Embeddings DB** | 50k models | Per variant | Reference 128D population table (`population.parquet`) | [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) |

---

<a id="origin-story"></a>
## 3. Origin Story — Why Theta Alone Wasn't Enough for LLM Forensics

### 💡 The Initial Hypothesis

In the local LLM ecosystem, quantized GGUFs, abliterated (uncensored) builds, language-patched forks, and modified MoE models circulate rapidly with little provenance. Running an untrusted weight file just to inspect its behavior carries real security risks (malicious pickle payloads, tampered chat templates, opaque modifications).

This sparked the original idea behind **Model-Genome**:

> **"Could we harness Weight Space Labs' Theta to encode distributed LLM weights without executing them—revealing a model's true lineage, edits, and safety profile like an X-ray?"**

### 🧱 The 5 Technical Barriers We Hit

Attempting to apply Theta directly to real-world local LLM weight forensics immediately surfaced **five fundamental gaps** between a research weight-space foundation model and a practical local security inspector:

| # | Barrier (Theta Alone) | Real-World Failure Mode | How `Model-Genome` Solves It |
|---:|---|---|---|
| **1** | **Format Barrier**<br /><sub>No native GGUF / quantized shard support</sub> | Local LLM distribution is dominated by **GGUF (`Q4_K_M`, `IQ3_S`, `Q2_0`, split shards)**, whereas Theta expects floating-point PyTorch `state_dict` / `safetensors`. | Built a dedicated **Tier 1 GGUF v2/v3 parser + multi-shard merger** with partial dequantization, structural geometry, and `blake2b` reference fingerprinting. |
| **2** | **Scale &amp; Memory Barrier**<br /><sub>50 GB target × 5.5 GB encoder</sub> | Real distributed LLMs reach 20–52 GB+, while Theta-1B itself is 5.5 GB. Loading both synchronously on every inspection triggers OOM or multi-minute freezes. | Designed a **3-Stage Progressive Engine (Stage 0 / 1 / 2)**. Stage 0+1 stays under ~200 MB RAM in 1–3s without loading Theta (`status=ready`); **Stage 2 async jobs** invoke Theta on demand with a strict 64-tensor / 64 MiB sampling cap. |
| **3** | **Forensic Resolution Barrier**<br /><sub>Global similarity ≠ concrete evidence</sub> | A 128D latent neighbor score cannot pinpoint **pickle RCE opcodes, Jinja template injections, truncated `.part` offsets, per-layer refusal ablation, added/output-altering layers, or MoE routing skew**. | Built **Tier 1 forensic analyzers** (`pickle_scan`, `jinja_scan`, `patch_probes`, `expert_genre`, `security_audit`, `compare`) that link concrete tensor/layer evidence directly to architecture blocks. |
| **4** | **Offline, Compatibility &amp; EXE Barrier**<br /><sub>Real environment fragility</sub> | `transformers v5` breaks `ThetaConfig` loading via `from_pretrained`; unknown tensor keys raise `LAPEStore` lookup errors; bundling PyTorch + Theta into a portable EXE bloats binaries to gigabytes; air-gapped labs forbid background downloads. | Engineered a standalone **`model_genome/theta/worker.py`** with offline direct loading (`meta` device + `assign=True`), **zero-LAPE fallback** for unseen tensors, and an **`external_python` bridge** from the ~34 MB EXE to a host Python runtime—failing closed to Tier 1 when unavailable. |
| **5** | **Single-Score Hazard**<br /><sub>Opaque risk numbers mislead analysts</sub> | Collapsing latent distance and security findings into a single "danger %" hides false positives and blurs the boundary between static inference and runtime behavior. | Enforced **5-Axis reporting × 5 independent security categories**, strictly separating DNA lineage similarity from security findings and labeling all MoE views as static estimations. |

### 🎯 The Breakthrough: Two-Tier Hybrid Architecture

Rather than forcing Theta to act as a silver bullet, **Model-Genome** anchors every inspection on a **fast, deterministic, zero-execution Tier 1 static forensic engine** and layers **Tier 2 Theta 128D weight-space matching** cleanly on top during Stage 2 for Gate C2–eligible `safetensors` / LoRA targets.

---

<a id="architecture"></a>
## 4. Architecture &amp; How It Works

### System Architecture

```mermaid
flowchart TB
    Input["Local Model File(s)<br/>(.gguf / .safetensors / .pt / .bin)"]

    subgraph Guard["Zero-Execution Guard (model_genome/guard/)"]
        FG["file_guard.py<br/>Read-only mmap + SHA-256 Before/After"]
        PS["pickle_scan.py<br/>pickletools Opcode Audit"]
        SS["safetensors_scan.py<br/>Header Bounds &amp; EOF Check"]
        JS["jinja_scan.py<br/>chat_template Regex Audit"]
    end

    subgraph Stage1["Stage 0 + Stage 1: Fast Static Engine (Sync / &lt;= 200 MB / 1–3s)"]
        GGUF["gguf_reader &amp; gguf_shard<br/>v2/v3 Index + Multi-Shard Merge"]
        DNA["dna_diff.py<br/>blake2b + Quant Geometry Top-5"]
        SEC["security_audit &amp; patch_probes<br/>Abliteration / Added Layer / Output Alter"]
        MOE["expert_genre &amp; dequant<br/>Static MoE 6-Genre Affinity"]
        CMP1["compare.py (Stage 1)<br/>3-Point Seek Fingerprint Diff"]
    end

    subgraph Stage2["Stage 2: Deep Verify Async Jobs (1-at-a-time / HTTP 409 Guard / Cancelable)"]
        CMP2["Streamed Full blake2b<br/>4 MiB Buffer + Real-time Progress"]
        GATE{"Gate C2 &amp; Format?<br/>safetensors + Theta Ready"}
        THETA_IN["In-Process Worker<br/>model_genome/theta/worker.py"]
        THETA_EXT["EXE External Python Bridge<br/>subprocess (HF_HUB_OFFLINE=1)"]
        POP[("Theta Model + LAPE<br/>+ 50k population.parquet<br/>128D Cosine Top-5")]
    end

    subgraph App["Broker &amp; UI"]
        API["FastAPI Broker (model_genome/broker/app.py)<br/>25 REST Endpoints + Shutdown Hook"]
        UI["3-Pane Cyber UI (web/)<br/>Native Edge WebView2 EXE / Browser / CLI"]
    end

    Input --> FG
    FG --> PS & SS & JS
    FG --> GGUF
    SS & GGUF --> DNA & SEC & MOE & CMP1
    DNA & SEC & MOE & CMP1 --> API
    API -->|POST /api/jobs/deep-*| CMP2
    CMP2 --> GATE
    GATE -->|Source Python + wsl-theta| THETA_IN
    GATE -->|Frozen EXE + External Python| THETA_EXT
    THETA_IN & THETA_EXT --> POP
    POP --> API
    API <--> UI
```

### 3-Stage Progressive Analysis Pipeline

| Stage | Name | Memory / I/O Budget | Latency | Mode | Operations |
|---:|---|---|---|---|---|
| **Stage 0** | **Header Triage** | A few MB | `< 0.2 s` | Sync | Format detection, GGUF/safetensors header bounds, split-shard discovery, corrupted `.gguf.part` check, Jinja regex audit, `controlvector` / `dflash2` classification |
| **Stage 1** | **Sampled Analysis** | ≤ 200 MB | `1 – 3 s` | Sync (`/api/analyze`, `/api/compare`) | Partial MoE gate decode (`F32`/`BF16`/`F16`/`Q8_0`/`Q4_0`/`IQ4_NL`/`Q4_K`/`Q6_K`) + real-vocab probes, sampled residual refusal projection, shard-merged DNA matching, 3-point seek compare (23 GB × 2 in ~2s / 235 MB RSS). Theta stays unloaded (`ready`) |
| **Stage 2** | **Deep Verify** | 4 MiB stream / 64 MiB cap | Async (progress + cancel) | Async Jobs (`/api/jobs/deep-*`) | **No-mmap 4 MiB streamed full `blake2b`** for both single-model verification and 2-model comparison (~62 MiB working-set delta on 51 GB GGUF, chunk progress &amp; instant cancel) plus **Theta 128D matching** for safetensors. Strictly serialized (1 concurrent job; HTTP 409 while active or `cancelling`) |

### Production Theta Engineering (`worker.py` &amp; `theta_adapter.py`)

- **Strict Offline Direct Loader**: Sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and bypasses `from_pretrained`, instantiating `ThetaModel` on `torch.device("meta")` and loading local `model.safetensors` with `load_state_dict(..., strict=True, assign=True)` (~0.06s load, full `transformers v5` compatibility).
- **Zero-LAPE Fallback**: Any tensor key absent from the bundled `LAPEStore` (e.g., novel architectures or draft modules) gracefully falls back to a zero vector (`lape_dim=512`) instead of crashing offline runs.
- **Bounded Sampling**: Reads at most **64 floating-point tensors / 64 MiB** from the target safetensors onto CPU without executing target weights, deterministically samples windows (up to 8 CPU / 32 CUDA), mean-pools &amp; L2-normalizes to 128D, and computes Top-5 cosine neighbors against `population.parquet`.
- **Frozen EXE `external_python` Bridge**: `dist/Model-Genome.exe` (~34 MB) omits heavy `torch`/`wsl-theta`/`pyarrow` wheels and bundles only the dependency-free `worker.py`. When a host Python with `wsl-theta` + `pyarrow` is detected (or configured via `LLM_DNA_THETA_PYTHON`), it streams JSONL progress events and cleanly terminates the subprocess on cancellation.

#### Gate C2 Runtime States

| `runtime_state` | Meaning |
|---|---|
| `running` | 🟢 Checkpoint files + `wsl-theta` runtime (`in_process` or `external_python`) ready for Stage 2 128D matching |
| `staged_no_runtime` | 🟡 Checkpoint files present, but `wsl-theta` runtime is not installed (Tier 1 static operates normally) |
| `incomplete` | 🟡 One or more required files (`model.safetensors`, `lape.safetensors`, `population.parquet`) are missing |
| `missing` | ⚪ No Theta checkpoint installed yet (can be downloaded manually via **⚙ Settings**; never auto-downloaded) |

### 3-Pane, 7-View Cyber UI

- **Left Sidebar**: Brand &amp; version header, live Theta status pill, 7-view navigation, **⚙ Settings**, persistent Security summary card, Metadata card (`▶ Stage 2 Deep Verify`, progress bar, cancel, copy hash), MoE mini-preview, `⏻ Shutdown` button, and collapsible rail toggle.
- **Center Pane (7 Views)**:
  1. **Overview** — **Interactive 2D SVG SF Schematic** (5-block pipeline, `ROUTER / GATING`, `RESIDUAL STREAM`, 6-genre hex MoE matrix, expert donut, click-synced), 4 KPI cards, DNA summary &amp; composition bar, 5-Axis summary, File Immutability Guard, Gate C1/C2/C3 status
  2. **Architecture** — Interactive `embed` / `ple` / `blocks` / `norm` / `head` block diagram synced with the right drawer
  3. **DNA Lineage** — Top-5 neighbor table with match basis (`exact hash` / `quant structure` / `draft`), DNA composition bar, and **local reference fingerprint enrollment / deletion**
  4. **Security Audit** — five weight categories, then nine <code>supply_chain</code> rows ([how to read](#supply-chain-nine)), with one-click jump to blocks
  5. **MoE Experts** — Layer selector, 4 visualization modes (Genre / Index / Modification Heatmap / Output Impact), 6 genre filter chips, per-expert inspector &amp; JSON copy
  6. **Layer Diff &amp; Compare** — Per-layer delta table + 2-model static comparison form (Stage 1 instant / Stage 2 full stream)
  7. **Abliteration &amp; Language Patches** — Refusal-direction projection profile &amp; vocabulary/LoRA/template evidence cards
- **Right Drawer (3 Tabs)**: `Detail` (selected block + 5-Axis report) · `Weight &amp; Patch Evidence` · `Lineage &amp; Safety` (Theta Gate C2 panel with one-click Stage 2 trigger + File Guard). Top bar includes **JP/EN toggle**, refined Dark/Light themes, `A+`/`A-` scaling, HTML/JSON export, and 50-entry history.

---

<a id="usage"></a>
## 5. Quickstart &amp; Usage

### Prerequisites

- **OS**: Windows 10 / 11 (Edge WebView2 runtime used for native standalone window)
- **Python**: `3.11+` (for source runs, CLI, or building the EXE)
- **Core Dependencies**: `fastapi`, `uvicorn[standard]`, `pydantic`, `pywebview`
- **Optional Tier 2 (Theta) Dependencies**: `wsl-theta`, `pyarrow` (Tier 1 runs 100% without them)

### A. Run from Source (Python)

```powershell
git clone https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome.git
cd Model-Genome

# Install core & dev dependencies
pip install -e ".[dev]"
# A wheel install also ships web/ and data/references/ (force-include in pyproject.toml)

# Launch native Edge WebView2 app window (auto-scans ports 8765..8799)
model-genome --serve --port 8765
```

Browser or headless server modes:

```powershell
# Open in external default web browser
model-genome --serve --port 8765 --browser

# Headless FastAPI broker only (http://127.0.0.1:8765/)
model-genome --serve --port 8765 --no-browser
```

### B. Build &amp; Run the Portable Standalone EXE

Run `Model-Genome` on Windows machines without installing Python. Web UI, reference fingerprints, refusal dictionaries, version metadata, and `worker.py` are bundled inside the single executable.

```powershell
pip install pyinstaller
python scripts/build_exe.py
```

Output layout:

```text
dist/
├── Model-Genome.exe  # ~34 MB, --noconsole, native WebView2 window
└── models/           # Optional Theta checkpoints, logs, history, and local reference DB
    └── README.txt
```

- **Double-click `dist\Model-Genome.exe`** to open the dedicated app window (no console flash).
- **CLI invocations via EXE**:

```powershell
dist\Model-Genome.exe --version
dist\Model-Genome.exe --serve --port 8765 --no-browser
dist\Model-Genome.exe --analyze "D:\models\example.gguf"
dist\Model-Genome.exe --compare "D:\models\base.gguf" "D:\models\patched.gguf"
```

### C. CLI One-Shot Analysis, 2-Model Compare, Enrollment &amp; HTML/JSON Export

```powershell
# Single-file static inspection (Stage 0+1 JSON + self-contained HTML report)
model-genome --analyze "D:\models\example.gguf" --out-json report.json --out-html report.html

# Two-model static comparison (verifies SHA-256 immutability for both files)
model-genome --compare "D:\models\base.gguf" "D:\models\patched.gguf"

# Enroll a local GGUF into the user reference DB (--deep uses 4 MiB streamed full blake2b)
model-genome --enroll "D:\models\my-base.gguf" --name "my-org/base-q4" --deep
```

### D. Optional Tier 2 (Theta 128D) Setup

> [!TIP]
> Theta is **completely optional**. Tier 1 static inspection, MoE affinity, security auditing, and 2-model comparison work out of the box without downloading anything. Follow these steps only if you want Stage 2 128D weight-space matching for `safetensors` / LoRA models.

1. **Install runtime packages** (for the portable EXE, installing in a host Python environment enables automatic `external_python` bridging):
   ```powershell
   pip install wsl-theta pyarrow
   ```
2. **Download a Theta variant via GUI**:
   - Open **⚙ Settings** in the left sidebar.
   - Select `theta-200M` (2.6 GB), `theta-1B` (5.5 GB, recommended), or `theta-3B` (14.9 GB) and start an explicit download (supports progress tracking, cancellation, deletion, and active-variant switching).
3. **Manual offline directory layout**:
   ```text
   models/                          # dist/models/ for EXE (or override via LLM_DNA_THETA_CACHE)
   └── theta-1B/                    # theta-200M / theta-1B / theta-3B
       ├── model/
       │   ├── config.json
       │   └── model.safetensors
       ├── preprocessing/
       │   ├── lape.safetensors
       │   ├── lape_config.json
       │   └── lape_index.json
       └── population.parquet       # from weightspacelabs/theta-embeddings
   ```
4. **Run Stage 2**: Inspect a `.safetensors` file, then click **"Run Theta 128D Matching (Stage 2)"** inside the right drawer's Theta panel (or **`▶ Stage 2 Deep Verify`** in the metadata card).

### Safe Shutdown

- **Native WebView2 Window (default / EXE double-click)**: Closing the window via `×` automatically stops `uvicorn` and exits cleanly with zero orphan processes or lingering ports. While a Stage 2 job runs, a confirmation dialog appears first (default "No"; "Yes" cancels the job, then exits).
- **Logs**: In resident mode, `models/model-genome.log` (2 MiB × 2 generations) records startup, exceptions, Stage 2 start/finish/failure/cancel, and the exit reason. Native crash stacks go to `models/model-genome-crash.log`. Check these first when the window disappears unexpectedly.
- **External Browser Mode (`--browser`)**:
  - **Closing the browser tab alone does not stop the backend server.**
  - Click **`⏻ Shutdown`** at the bottom of the left sidebar (with inline confirmation) or press <kbd>Ctrl</kbd>+<kbd>C</kbd> in the console.
  - If a port-in-use error occurs, stop any existing `Model-Genome.exe` (or `python.exe` during development) via Task Manager before restarting.

---

<a id="api-and-config"></a>
## 6. Configuration &amp; REST API Reference

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_DNA_MODELS_DIR` | `<repo>/models` (`dist/models` when frozen) | Overrides the default models &amp; Theta directory |
| `LLM_DNA_THETA_CACHE` | *(unset)* | Highest-priority Theta checkpoint lookup root (order: `LLM_DNA_THETA_CACHE` → `models_dir()` → `~/.cache/wsl-theta`) |
| `LLM_DNA_THETA_PYTHON` | *(unset)* | Explicit path to external Python interpreter used by the frozen EXE for `worker.py` |
| `MODEL_GENOME_DIALOG_DIR` | *(unset)* | Initial folder for the file dialog, used only when `models/` has no weights |

### REST API Endpoints (25 Total)

<details>
<summary><strong>Expand full endpoint table (FastAPI Broker: <code>model_genome/broker/app.py</code>)</strong></summary>

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/version` | Returns package version read from `pyproject.toml` |
| `GET` | `/api/diagnose` | Environment &amp; Gate C1 / C2 (Theta runtime state) / C3 diagnostics |
| `GET` | `/api/models` | Recursive listing of model weight files under `models/` (up to 200) |
| `POST` | `/api/pick-file` | Opens native Windows file picker (WebView2 modal parent / Win32 `GetOpenFileNameW`) |
| `GET` | `/api/references` | Lists built-in and user-enrolled reference fingerprints |
| `POST` | `/api/references/enroll` | Enrolls a local GGUF into the user reference DB (supports 4 MiB full streaming) |
| `DELETE` | `/api/references/{model_id}` | Deletes a user-enrolled reference fingerprint |
| `POST` | `/api/analyze` | Synchronous **Stage 0+1** single-model inspection (`InspectionJobResult`) |
| `POST` | `/api/compare` | Synchronous **Stage 1** 3-point fingerprint comparison (`ModelCompareResult`) |
| `POST` | `/api/jobs/deep-analyze` | Starts async **Stage 2** deep verify + Theta 128D job (HTTP `409` if another Stage 2 job is active) |
| `POST` | `/api/jobs/deep-compare` | Starts async **Stage 2** streamed full 2-model comparison (HTTP `409` if busy) |
| `GET` | `/api/jobs` | Lists Stage 2 jobs, newest first, without `result` (used to reconnect after a UI reload) |
| `GET` | `/api/jobs/{job_id}` | Polls Stage 2 job status (`queued` / `running` / `cancelling` / `completed` / `cancelled` / `failed`), real-time progress, and final result |
| `POST` | `/api/jobs/{job_id}/cancel` | Requests cancellation of active Stage 2 job (terminates external Theta subprocess) |
| `GET` | `/api/history` | Lists persisted analysis/compare history (up to 50 recent entries) |
| `GET` | `/api/history/{entry_id}` | Fetches a saved history entry |
| `DELETE` | `/api/history/{entry_id}` | Deletes a saved history entry |
| `POST` | `/api/export/html` | Generates a self-contained HTML forensic report |
| `GET` | `/api/settings/theta` | Lists Theta catalog (`200M` / `1B` / `3B`), disk footprint, and active variant |
| `POST` | `/api/settings/theta/select` | Selects active Theta variant |
| `POST` | `/api/settings/theta/download` | Starts explicit user-initiated download of a Theta variant from Hugging Face |
| `GET` | `/api/settings/theta/download/{job_id}` | Polls Theta download progress |
| `POST` | `/api/settings/theta/download/{job_id}/cancel` | Cancels an in-progress Theta download |
| `DELETE` | `/api/settings/theta/{variant_id}` | Deletes a locally installed Theta variant |
| `POST` | `/api/shutdown` | Cleanly shuts down the backend server and native window |

</details>

---

<a id="verification"></a>
## 7. Verification &amp; Quality Assurance

Changes are verified across unit/API tests, `TEST.py` capability probes, All_Status user stories, and frontend JS syntax &amp; polling harness checks. Push and pull requests run the same checks plus `ruff check` via `.github/workflows/ci.yml`. **This README does not pin pytest counts or claim “all passing” without a log** — use local or CI output as source of truth. Local All_Status totals: [`docs/user-stories/summary.md`](docs/user-stories/summary.md). Phase 13 gates and out-of-scope checks (remote CI, manual UI, public release) are in [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md).

```powershell
# 1. Unit & API integration tests
python -m pytest -q

# 2. Capability probes (zero-execution, immutability, MoE, compare, EXE bridge, Stage 2, etc.)
python TEST.py

# 3. All_Status user-story runner (DNA-001–029)
python scripts/run-user-story-tests.py

# 4. Frontend JS syntax (same as .github/workflows/ci.yml — one file per command)
node --check web/i18n.js
node --check web/schematic.js
node --check web/app.js

# 5. Node harnesses
node tests/js/poll_job_harness.js
node tests/js/supply_chain_harness.js
```

---

<a id="repo-layout"></a>
## 8. Repository Layout &amp; Docs Index

<details>
<summary><strong>View directory tree</strong></summary>

```text
Model-Genome/
├── model_genome/
│   ├── guard/          # Zero-execution guards (file_guard, pickle_scan, safetensors_scan, jinja_scan)
│   ├── parsers/        # GGUF v2/v3 reader (latest ggml types TQ1_0–F8_E4M3, unknown-quant structure inference), multi-shard resolver, 4 MiB streaming tensor I/O
│   ├── scan/           # DNA lineage, 2-model compare, MoE (dequant/vocab_probe), patch probes, security audit, Stage 2 jobs, Theta adapter
│   ├── references/     # Local reference fingerprint enrollment & store (store.py)
│   ├── theta/          # Self-contained Theta 128D worker (worker.py), catalog, prefs, explicit downloader
│   ├── schema/         # Pydantic data contracts (report.py)
│   ├── broker/         # FastAPI local broker (app.py, 25 endpoints)
│   ├── applog.py       # Rotating persistent log (model-genome.log) & faulthandler crash log
│   ├── history.py      # 50-entry analysis history persistence
│   ├── report_export.py# Self-contained HTML report exporter
│   ├── cli.py          # CLI (`model-genome`) & native WebView2 window entrypoint
│   ├── file_dialog.py  # Native modal file dialog
│   └── paths.py        # Source checkout & frozen PyInstaller path resolution
├── web/                # 3-Pane, 7-View SF Cyber UI (index.html, styles.css, app.js, schematic.js, i18n.js)
├── data/references/    # Reference fingerprints (fingerprints.json) & refusal vectors (refusal_direction.json)
├── scripts/            # build_exe.py, launcher.py, user_story_catalog.py, run-user-story-tests.py
├── tests/              # pytest suite, JS polling harness, synthetic GGUF fixture builder
├── docs/               # Architecture docs, Phase 00–13 plans, ER design board, All_Status QA, dev diaries
├── TEST.py             # Capability probes (PROBE)
├── pyproject.toml      # Single source of truth for version (`v1.3.0`) & dependencies
├── CHANGELOG.md        # Keep a Changelog release history
├── README.md           # Japanese Documentation
└── README.en.md        # English Documentation (this page)
```

</details>

### Internal Documentation (Japanese)

- 📘 **Documentation Index**: [`docs/00-index.md`](docs/00-index.md)
- 🏛 **System Architecture**: [`docs/01-architecture.md`](docs/01-architecture.md)
- 📜 **Data &amp; API Contracts**: [`docs/02-data-contracts.md`](docs/02-data-contracts.md)
- ⚙️ **Phase 06 (Progressive Stage 0/1/2)**: [`docs/PHASE-06-progressive-and-accuracy.md`](docs/PHASE-06-progressive-and-accuracy.md)
- 🧠 **Phase 07 (Theta Runtime &amp; EXE Bridge)**: [`docs/PHASE-07-runtime-and-precision.md`](docs/PHASE-07-runtime-and-precision.md)
- 🔬 **Phase 08–11 (Quant Dequant, Enrollment, Export/History, v1.0)**: [`PHASE-08`](docs/PHASE-08-dequant-and-probes.md) · [`PHASE-09`](docs/PHASE-09-reference-enrollment.md) · [`PHASE-10`](docs/PHASE-10-export-and-history.md) · [`PHASE-11`](docs/PHASE-11-v1-release.md)
- 🛰 **Phase 12 (Model-Genome UI, 2D SVG SF Schematic, JP/EN)**: [`docs/PHASE-12-model-genome-ui.md`](docs/PHASE-12-model-genome-ui.md)
- 🔗 **Phase 13 (supply-chain nine checks, `supply_chain`)**: [`docs/PHASE-13-supply-chain.md`](docs/PHASE-13-supply-chain.md)
- ✅ **All_Status User-Story QA**: [`docs/user-stories/README.md`](docs/user-stories/README.md)
- 📝 **Changelog**: [`CHANGELOG.md`](CHANGELOG.md)

---

<a id="theta-references"></a>
## 9. Official Theta Links, Papers &amp; Credits

`Model-Genome`'s Tier 2 (128D weight-space latent matching) builds on **Theta** and the 50k population embeddings released by **Weight Space Labs**. Please visit their official resources below:

### 🌐 Weight Space Labs — Official Theta Resources

| Resource | Link |
|---|---|
| **Official Blog &amp; Technical Writeup** | [Weight Space Labs — Theta: A Foundation Model of Neural Networks](https://weightspacelabs.ai/theta/) |
| **Official GitHub Repository** | [`weightspacelabs/theta`](https://github.com/weightspacelabs/theta) |
| **PyPI Package** | [`wsl-theta`](https://pypi.org/project/wsl-theta/) |
| **Hugging Face Collection** | [`weightspacelabs/theta` Collection](https://huggingface.co/collections/weightspacelabs/theta) |
| **Checkpoints (200M / 1B / 3B)** | [`theta-200M`](https://huggingface.co/weightspacelabs/theta-200M) · [`theta-1B`](https://huggingface.co/weightspacelabs/theta-1B) · [`theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) |
| **50k Model Embeddings Dataset** | [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) |
| **Evaluation Model Zoos** | [`weightspacelabs/eval-model-zoos`](https://huggingface.co/collections/weightspacelabs/eval-model-zoos) |

### 📚 Related Research (Weight Space Learning)

- **SANE** — Schürholt et al. ([arXiv:2406.09997](https://arxiv.org/abs/2406.09997))
- **HuggingSANE** — Falk et al. ([arXiv:2510.02096](https://arxiv.org/abs/2510.02096))
- **GeoSANE** — Hanna et al. ([arXiv:2603.23408](https://arxiv.org/abs/2603.23408))
- **WeightCLIP** — Asefaw et al. ([arXiv:2607.03551](https://arxiv.org/abs/2607.03551))
- **A Survey of Weight Space Learning** — Han et al. ([arXiv:2603.10090](https://arxiv.org/abs/2603.10090))

<details>
<summary><strong>Official Theta BibTeX Citation</strong></summary>

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}
```

</details>

---

<a id="policy"></a>
## 10. Limitations, Security Policy &amp; Versioning

> [!WARNING]
> **Boundaries of Static Estimation &amp; Heuristics**
> - **MoE Expert Layout** is a **static affinity estimation** derived from weights and vocabulary projections — not runtime inference firing rates.
> - **Abliteration &amp; Patch Signals** surface structural and geometric evidence; they are **not** a guarantee that a model is uncensored, safe, or malicious at runtime.
> - **Nine supply-chain checks** are offline regex/string heuristics — hints only. They do not download samples, resolve live IoCs, or auto-compare against vendor-official templates. **False positives and false negatives are possible.**
> - Co-located `tokenizer_config.json` / `Modelfile`: **256 KiB max per file**; association with the weight file is not guaranteed.
> - **`.pt` / `.bin` Files** undergo `pickletools` static opcode auditing only and are never deserialized.

- **GGUF**: v2 and v3 are read (both use 64-bit tensor and KV counts). v1 is rejected.
- **State-changing API**: `POST` / `PUT` / `PATCH` / `DELETE` require `X-Model-Genome-Request: 1`. An HTML form cannot send it. When `Origin` is present, only loopback on the same port is accepted.
- **License**: [`LICENSE`](LICENSE) at the repository root. All rights reserved; redistribution is not granted.
- **Network Boundary**: Standard inspection runs 100% offline. Outbound traffic occurs solely when a user explicitly downloads a Theta variant from the **⚙ Settings** view.
- **Git Exclusion Policy**: PyInstaller build outputs (`dist/`, `build/`, `*.exe`), Theta weights (`models/theta-*`), and user-inspected weight files (`*.gguf`, `*.safetensors`, `*.parquet`) are excluded via `.gitignore`.
- **Versioning**: [`pyproject.toml`](pyproject.toml) (`[project].version`, currently **`v1.3.0`**) is the single source of truth read by the UI header, CLI `--version`, and `/api/version`.

---

<div align="center">
  <sub>Built with strict Zero-Execution forensics &amp; powered by Weight Space Labs Theta · <a href="#toc">▲ Back to Top</a> · <a href="README.md">🇯🇵 日本語版</a></sub>
</div>
