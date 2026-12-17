# Model-Genome — release integrity (Phase 17)

Manual, opt-in workflow only. **No automatic publishing**, no PyPI upload, no GitHub Release creation from CI.

## Pinned environment (Windows / CPython 3.12)

| File | Role |
|---|---|
| `requirements-release.lock` | Pinned runtime (`pyproject` + `dev` extras), **editables** (editable install), **hatchling**, **pyinstaller**, and closure for **CPython 3.12 on `x86_64-pc-windows-msvc`** |

Regenerate (needs PyPI/index or a populated wheelhouse; do not hand-edit pins):

```powershell
@"
editables
hatchling
pyinstaller
"@ | Set-Content -Encoding utf8 .release-build.in
uv pip compile pyproject.toml .release-build.in --all-extras `
  --python-version 3.12 --python-platform x86_64-pc-windows-msvc `
  -o requirements-release.lock
Remove-Item .release-build.in
```

Replay:

```powershell
uv venv .venv-release --python 3.12
uv pip sync requirements-release.lock --python .venv-release\Scripts\python.exe
uv pip install --python .venv-release\Scripts\python.exe --no-deps --no-build-isolation -e .
```

**Limits:** `uv pip compile` needs an index unless every wheel is already cached. `uv pip sync` uses the lock interpreter path explicitly (uv-created venvs do not ship `pip`).

## SBOM and signatures

| Artifact | Scope | Signed? |
|---|---|:---:|
| `release-manifest.json` | SHA-256 of staged release files only | No |
| `sbom.cyclonedx.json` | Transitive closure of **installed** distributions named by `--sbom-roots` (default: `model-genome`, `hatchling`, `pyinstaller`) in the **release venv** — not global site-packages | No |
| `provenance.local.json` | Git revision, dirty flag, tool versions; absolute/private paths redacted | **No** (filename + schema say unsigned) |
| `LICENSE-NOTICES.txt` | Project `LICENSE` + dependency license **metadata** (missing → `UNKNOWN`) | No |

CI **opt-in** attestation (`attest` input) is separate from `provenance.local.json` and does not sign the SBOM or manifest.

## Local build + metadata (wheel + Windows EXE)

Canonical EXE build: `scripts/build_exe.py` (PyInstaller CLI, workspace-relative paths only; **no** checked-in `.spec` required).

```powershell
uv venv .venv-release --python 3.12
uv pip sync requirements-release.lock --python .venv-release\Scripts\python.exe
uv pip install --python .venv-release\Scripts\python.exe --no-deps --no-build-isolation -e .
.\.venv-release\Scripts\python.exe -m hatchling build -t wheel -o dist
.\.venv-release\Scripts\python.exe scripts/build_exe.py

New-Item -ItemType Directory -Force dist\release | Out-Null
Copy-Item dist\*.whl, dist\Model-Genome.exe, LICENSE dist\release\

.\.venv-release\Scripts\python.exe scripts/release_manifest.py write --root dist\release --out-dir dist\release-metadata
.\.venv-release\Scripts\python.exe scripts/release_manifest.py verify --root dist\release --manifest dist\release-metadata\release-manifest.json
```

## CI (`release-integrity.yml`)

- Trigger: **`workflow_dispatch` only** on branch **`master`**
- Locked `.venv-release`, wheel (`hatchling build -t wheel`), EXE (`scripts/build_exe.py`), metadata + verify
- Staged artifact root includes **`LICENSE`**, wheel, and `Model-Genome.exe`
- **Opt-in** `attest`: attests **both** wheel and EXE in one job; `attestations: write` + `id-token: write` only there
- No repository secrets, no publish steps

## Distribution paths (second path)

| Form | Data / UI |
|---|---|
| Source / editable | `web/`, `data/references/` via hatch `force-include` |
| Wheel | Same paths adjacent to package in site-packages |
| EXE | `web/`, `data/references/`, `pyproject.toml`, `model_genome/theta/worker.py` via `scripts/build_exe.py` |

Manifest verification does not replace smoke tests (`TEST.py`, user stories).