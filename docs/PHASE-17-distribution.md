# Phase 17 — 配布・整合性メタ（v1.4.0 WS）

**状態**: **手元実装済み**（MIT・文書・スクリプト）。**公開配布・attestation 本番運用は未**。

## ライセンス

- **MIT**（Copyright (c) 2026 Model-Genome）。`LICENSE` と `pyproject.toml` `license = "MIT"`、**2026-12-17 採用済み**。
- 旧「All rights reserved」文言は置換済み（履歴は `CHANGELOG` 未追記の間は git を参照）。

## 成果物

| パス | 役割 |
|---|---|
| `SECURITY.md` | 脆弱性報告・スコープ外・manifest 検証手順 |
| `scripts/release_manifest.py` | `write` / `verify`、SHA-256 manifest、オプション CycloneDX 風 SBOM、`provenance.local.json`（**未署名**） |
| `scripts/build_exe.py` | PyInstaller 正本（チェックイン `.spec` 必須ではない） |
| `requirements-release.lock` | Windows / CPython 3.12 pin |
| `docs/RELEASE.md` | 手順正本 |
| `.github/workflows/release-integrity.yml` | **`workflow_dispatch` のみ**。`attest` は入力で opt-in |

## 境界

- `ci.yml`（push/PR）: pytest・TEST.py・ruff・Node harness。**配布メタは自動生成しない**。
- 自動 PyPI / GitHub Release / 秘密鍵同梱 **なし**。
- `provenance.local.json` と GitHub attest は別物（`RELEASE.md`）。

## 第二経路

| 形 | UI / データ |
|---|---|
| wheel / editable | `pyproject` hatch `force-include` で `web/`・`data/references/` |
| EXE | `build_exe.py` が同梱パスを解決 |

manifest verify は smoke（`TEST.py`・user stories）の代替ではない。

## 外部独立検証（延期）

- **IV-3**: 第三者が `requirements-release.lock` で再ビルドし manifest が一致すること。
- **IV-4**: `release-integrity.yml` で `attest: true` を手動実行し artifact を確認すること。

## 検証

```text
python -m pytest -q tests/test_release_manifest.py
```

ローカルフル手順は `docs/RELEASE.md`（venv・wheel・EXE・`release_manifest.py verify`）。

## 参照

- [RELEASE.md](./RELEASE.md) · [SECURITY.md](../SECURITY.md) · [ROADMAP.md](./ROADMAP.md)