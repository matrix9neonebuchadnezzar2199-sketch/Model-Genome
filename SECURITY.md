# Security Policy

## Scope

Model-Genome inspects model **weight files and sidecar metadata statically** (no inference, no pickle execution). This policy covers the application source, release binaries (wheel / Windows EXE), and the release-integrity metadata produced by `scripts/release_manifest.py`.

Out of scope: abuse of third-party model weights, jailbreaks, or malware delivered inside weights you choose to analyze. We do not provide operational bypass guidance for live systems.

## Supported versions

Security fixes are applied on the current minor release line published in `pyproject.toml` / `CHANGELOG.md`. Older tags receive fixes only when feasible.

## Reporting a vulnerability

**Do not** open public GitHub issues for security reports.

Use **[GitHub Private vulnerability reporting](https://github.com/matrix9neonebuchadnezzar2199-sketch/Model-Genome/security/advisories/new)** for this repository (preferred).

If private reporting is unavailable, contact the repository owner via the communication channel already used for maintainer coordination for this project. We do not list placeholder or unmonitored email addresses here.

Include: affected version, platform, reproduction steps, and impact. We aim to acknowledge within **7 days** and provide a remediation timeline when confirmed.

## Release integrity

Official release assets should ship with:

- `release-manifest.json` (SHA-256 over release binaries)
- `sbom.cyclonedx.json` (transitive closure of distributions **installed in the release venv** for `--sbom-roots`; not host site-packages; licenses from wheel metadata only)
- `provenance.local.json` (**unsigned** — not a cryptographic signature; local build record only)
- `LICENSE-NOTICES.txt`

Verify locally:

```powershell
python scripts/release_manifest.py verify --root dist\release --manifest dist\release-metadata\release-manifest.json
```

Treat unsigned provenance as informational only, not as cryptographic proof of origin.

## Safe harbor

Good-faith research on copies you own in an isolated lab environment is welcome. Do not test against systems or data you do not own or lack explicit permission to test.