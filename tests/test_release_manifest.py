from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts import release_manifest as rm

SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def test_stream_sha256_and_manifest_order(tmp_path: Path) -> None:
    (tmp_path / "b.bin").write_bytes(b"beta")
    (tmp_path / "a.bin").write_bytes(b"alpha")
    manifest = rm.build_manifest(tmp_path)
    assert [row["path"] for row in manifest["files"]] == ["a.bin", "b.bin"]
    for row in manifest["files"]:
        assert SHA256_RE.fullmatch(row["sha256"])
        assert row["bytes"] == len((tmp_path / row["path"]).read_bytes())


def test_verify_ok_and_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "dist"
    root.mkdir()
    artifact = root / "tool.whl"
    artifact.write_bytes(b"wheel-bytes")
    manifest_path = tmp_path / "release-manifest.json"
    manifest_path.write_text(json.dumps(rm.build_manifest(root)) + "\n", encoding="utf-8")
    rm.verify_manifest(root, manifest_path)

    artifact.write_bytes(b"tampered")
    with pytest.raises(SystemExit):
        rm.verify_manifest(root, manifest_path)


def test_verify_extra_file_fails(tmp_path: Path) -> None:
    root = tmp_path / "dist"
    root.mkdir()
    (root / "one.bin").write_bytes(b"1")
    manifest_path = tmp_path / "release-manifest.json"
    manifest_path.write_text(json.dumps(rm.build_manifest(root)) + "\n", encoding="utf-8")
    (root / "two.bin").write_bytes(b"2")
    with pytest.raises(SystemExit):
        rm.verify_manifest(root, manifest_path)


def test_denied_env_rejected(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=x\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        rm.build_manifest(tmp_path)


def test_sanitize_export_path_relative_to_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    nested = repo / "pkg" / "x.txt"
    nested.parent.mkdir(parents=True)
    nested.write_text("ok", encoding="utf-8")
    assert rm._sanitize_export_path(str(nested.resolve()), repo_root=repo) == "pkg/x.txt"


def test_installed_closure_includes_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDist:
        version = "1.0.0"
        metadata = {"Name": "model-genome"}

        @property
        def requires(self) -> list[str]:
            return ["pydantic>=2"]

    class FakePydantic:
        version = "2.0.0"
        metadata = {"Name": "pydantic", "License-Expression": "MIT"}

        @property
        def requires(self) -> list[str]:
            return None

    def fake_distribution(name: str):
        if name == "model-genome":
            return FakeDist()
        if name == "pydantic":
            return FakePydantic()
        raise rm.PackageNotFoundError(name)

    monkeypatch.setattr(rm, "distribution", fake_distribution)
    closure = rm.installed_distribution_closure(["model-genome"])
    names = {c["name"] for c in closure["components"]}
    assert names == {"model-genome", "pydantic"}


def test_cyclonedx_sbom_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDist:
        version = "1.0.0"
        metadata = {"Name": "model-genome", "License-Expression": "MIT"}

        @property
        def requires(self) -> list[str]:
            return None

    monkeypatch.setattr(rm, "distribution", lambda _n: FakeDist())
    bom = rm.build_cyclonedx_sbom(project_name="model-genome", project_version="1.4.0", roots=["model-genome"])
    assert bom["bomFormat"] == "CycloneDX"
    assert bom["specVersion"] == "1.5"
    assert bom["metadata"]["component"]["version"] == "1.4.0"
    assert bom["components"][0]["purl"].startswith("pkg:pypi/")