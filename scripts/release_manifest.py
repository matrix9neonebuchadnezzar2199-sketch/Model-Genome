"""Release integrity: streaming SHA-256 manifest, CycloneDX SBOM, unsigned provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import deque
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution, version as pkg_version
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

MANIFEST_SCHEMA = "model-genome-release-manifest/1"
PROVENANCE_SCHEMA = "model-genome-provenance/local-unsigned/1"
CHUNK_BYTES = 1_048_576
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
DENY_NAMES = frozenset({".env", ".env.local", ".env.production"})
DENY_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx"})
DENY_SUBSTRINGS = frozenset({"id_rsa", "id_dsa", "credentials", "secrets"})
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_HOME_MARKERS = (
    re.compile(r"^[A-Za-z]:[\\/]Users[\\/][^\\/]+", re.IGNORECASE),
    re.compile(r"^/home/[^/]+"),
    re.compile(r"^/Users/[^/]+"),
)


def _eprint(message: str) -> None:
    print(message, file=sys.stderr)


def _fail(message: str, code: int = 1) -> None:
    _eprint(message)
    raise SystemExit(code)


def _posix_rel(root: Path, path: Path) -> str:
    rel = path.relative_to(root)
    return PurePosixPath(rel.as_posix()).as_posix()


def _is_denied(rel_posix: str) -> bool:
    name = PurePosixPath(rel_posix).name
    lower = rel_posix.lower()
    if name in DENY_NAMES:
        return True
    if any(part in DENY_NAMES for part in PurePosixPath(rel_posix).parts):
        return True
    if any(marker in lower for marker in DENY_SUBSTRINGS):
        return True
    if any(lower.endswith(suf) for suf in DENY_SUFFIXES):
        return True
    return False


def _sanitize_export_path(value: str, *, repo_root: Path | None) -> str:
    if repo_root is not None:
        try:
            probe = Path(value)
            if probe.is_absolute():
                rel = probe.resolve().relative_to(repo_root.resolve())
                return PurePosixPath(rel.as_posix()).as_posix()
        except (OSError, ValueError):
            pass
    if _WINDOWS_DRIVE.match(value) or value.startswith("\\\\"):
        return "<absolute-path-redacted>"
    for pattern in _HOME_MARKERS:
        if pattern.match(value):
            return "<home-path-redacted>"
    return value


def stream_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
            total += len(block)
    return digest.hexdigest(), total


def iter_release_files(root: Path) -> list[Path]:
    if not root.is_dir():
        _fail(f"root is not a directory: {root}")
    files: list[Path] = []
    for candidate in root.rglob("*"):
        if not candidate.is_file():
            continue
        rel = _posix_rel(root, candidate)
        if _is_denied(rel):
            _fail(f"refusing sensitive or secret path in release root: {rel}")
        files.append(candidate)
    files.sort(key=lambda p: _posix_rel(root, p))
    return files


def build_manifest(root: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for path in iter_release_files(root):
        digest, size = stream_sha256(path)
        entries.append(
            {
                "path": _posix_rel(root, path),
                "sha256": digest,
                "bytes": size,
            }
        )
    return {
        "schema": MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "root": ".",
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "files": entries,
    }


def verify_manifest(root: Path, manifest_path: Path) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != MANIFEST_SCHEMA:
        _fail(f"unsupported manifest schema: {payload.get('schema')!r}")
    expected_files = payload.get("files")
    if not isinstance(expected_files, list):
        _fail("manifest files entry is not a list")

    by_path: dict[str, dict[str, Any]] = {}
    for row in expected_files:
        if not isinstance(row, dict):
            _fail("manifest row is not an object")
        rel = row.get("path")
        digest = row.get("sha256")
        size = row.get("bytes")
        if not isinstance(rel, str) or not isinstance(digest, str) or not isinstance(size, int):
            _fail(f"invalid manifest row: {row!r}")
        if not SHA256_RE.fullmatch(digest):
            _fail(f"invalid sha256 in manifest: {rel}")
        if _is_denied(rel):
            _fail(f"manifest lists denied path: {rel}")
        if rel in by_path:
            _fail(f"duplicate manifest path: {rel}")
        by_path[rel] = row

    disk_paths = {_posix_rel(root, p) for p in iter_release_files(root)}
    manifest_paths = set(by_path)
    extra = sorted(disk_paths - manifest_paths)
    missing = sorted(manifest_paths - disk_paths)
    if extra:
        _fail("files present on disk but missing from manifest:\n  " + "\n  ".join(extra))
    if missing:
        _fail("files listed in manifest but missing on disk:\n  " + "\n  ".join(missing))

    mismatches: list[str] = []
    for rel, row in sorted(by_path.items()):
        target = root / Path(*PurePosixPath(rel).parts)
        digest, size = stream_sha256(target)
        if digest != row["sha256"] or size != row["bytes"]:
            mismatches.append(f"{rel}: expected {row['sha256']} ({row['bytes']} bytes), got {digest} ({size} bytes)")
    if mismatches:
        _fail("manifest hash mismatch:\n  " + "\n  ".join(mismatches))


def _requirement_names(requires: list[str] | None) -> list[str]:
    if not requires:
        return []
    names: list[str] = []
    for req in requires:
        try:
            names.append(canonicalize_name(Requirement(req).name))
        except Exception:
            continue
    return names


def installed_distribution_closure(roots: list[str]) -> dict[str, Any]:
    """Resolve dependency closure from installed distribution metadata only."""
    queue: deque[str] = deque(canonicalize_name(r) for r in roots)
    seen: set[str] = set()
    missing_roots: list[str] = []

    while queue:
        name = queue.popleft()
        if name in seen:
            continue
        seen.add(name)
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            if name in {canonicalize_name(r) for r in roots}:
                missing_roots.append(name)
            continue
        for dep in _requirement_names(dist.requires):
            if dep not in seen:
                queue.append(dep)

    components: list[dict[str, Any]] = []
    for name in sorted(seen):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        meta = dist.metadata
        lic = _license_from_metadata(meta)
        components.append(
            {
                "type": "library",
                "name": meta.get("Name") or name,
                "version": dist.version,
                "purl": f"pkg:pypi/{canonicalize_name(meta.get('Name') or name)}@{dist.version}",
                "licenses": lic,
            }
        )

    return {
        "roots": roots,
        "missing_roots": missing_roots,
        "components": components,
    }


def _license_from_metadata(meta: Any) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    expression = meta.get("License-Expression")
    if expression:
        entries.append({"expression": str(expression)})
        return entries
    text = meta.get("License")
    if text:
        entries.append({"name": str(text).strip()[:512]})
    return entries


def build_cyclonedx_sbom(*, project_name: str, project_version: str, roots: list[str]) -> dict[str, Any]:
    closure = installed_distribution_closure(roots)
    if closure["missing_roots"]:
        _fail(
            "SBOM roots not installed in active environment: "
            + ", ".join(closure["missing_roots"])
            + " (install requirements-release.lock first)"
        )
    serial = hashlib.sha256(
        json.dumps(closure["components"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:32]
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "tools": [{"name": "release_manifest.py", "version": "1.0.0"}],
            "component": {
                "type": "application",
                "name": project_name,
                "version": project_version,
            },
        },
        "components": closure["components"],
    }


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def git_state(repo_root: Path) -> dict[str, Any]:
    rev = _run_git(repo_root, "rev-parse", "HEAD")
    if rev.returncode != 0:
        return {"available": False, "revision": None, "dirty": None, "dirty_count": 0, "dirty_paths": []}
    porcelain = _run_git(repo_root, "status", "--porcelain")
    dirty_lines = [line for line in porcelain.stdout.splitlines() if line.strip()]
    dirty_paths: list[str] = []
    for line in dirty_lines:
        path_part = line[3:].strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1]
        dirty_paths.append(_sanitize_export_path(path_part, repo_root=repo_root))
    short = _run_git(repo_root, "rev-parse", "--short", "HEAD")
    return {
        "available": True,
        "revision": rev.stdout.strip(),
        "revision_short": short.stdout.strip() if short.returncode == 0 else rev.stdout.strip()[:12],
        "dirty": bool(dirty_lines),
        "dirty_count": len(dirty_lines),
        "dirty_paths": dirty_paths,
    }


def _optional_tool_version(distribution_name: str) -> str | None:
    try:
        return pkg_version(distribution_name)
    except PackageNotFoundError:
        return None


def tool_versions() -> dict[str, str | None]:
    return {
        "python": sys.version.split()[0],
        "uv": _read_executable_version("uv", ["--version"]),
        "hatchling": _optional_tool_version("hatchling"),
        "pyinstaller": _optional_tool_version("pyinstaller"),
    }


def _read_executable_version(cmd: str, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            [cmd, *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    line = (proc.stdout or proc.stderr).strip().splitlines()
    return line[0] if line else None


def build_provenance(*, repo_root: Path, project_version: str) -> dict[str, Any]:
    git = git_state(repo_root)
    return {
        "schema": PROVENANCE_SCHEMA,
        "unsigned": True,
        "signature": None,
        "project_version": project_version,
        "repository": {
            "name": repo_root.name,
            "root_redacted": True,
        },
        "vcs": {
            **git,
        },
        "build": {
            "timestamp_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "platform": sys.platform,
            "tools": tool_versions(),
        },
    }


def build_license_notices(roots: list[str]) -> str:
    closure = installed_distribution_closure(roots)
    lines: list[str] = [
        "Model-Genome release — third-party license notices",
        "Generated from installed distribution metadata (expressions only; not legal advice).",
        "",
    ]
    project_license = Path("LICENSE")
    if project_license.is_file():
        lines.extend(["=== Model-Genome (project LICENSE) ===", project_license.read_text(encoding="utf-8").strip(), ""])
    for comp in closure["components"]:
        name = comp["name"]
        ver = comp["version"]
        licenses = comp.get("licenses") or []
        lines.append(f"=== {name} {ver} ===")
        if licenses:
            for lic in licenses:
                if "expression" in lic:
                    lines.append(f"License-Expression: {lic['expression']}")
                elif "name" in lic:
                    lines.append(f"License: {lic['name']}")
        else:
            lines.append("License: UNKNOWN (no License-Expression/License in wheel metadata)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def read_project_version(repo_root: Path) -> str:
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"(?P<v>[^"]+)"', text, re.MULTILINE)
    if not match:
        _fail("could not read project version from pyproject.toml")
    return match.group("v")


def cmd_write(args: argparse.Namespace) -> None:
    repo_root = Path(args.repo_root).resolve()
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(root)
    manifest_path = out_dir / "release-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    project_version = read_project_version(repo_root)
    roots = [r.strip() for r in args.sbom_roots.split(",") if r.strip()]
    sbom = build_cyclonedx_sbom(
        project_name="model-genome",
        project_version=project_version,
        roots=roots,
    )
    sbom_path = out_dir / "sbom.cyclonedx.json"
    sbom_path.write_text(json.dumps(sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    provenance = build_provenance(repo_root=repo_root, project_version=project_version)
    prov_path = out_dir / "provenance.local.json"
    prov_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    notices = build_license_notices(roots)
    notices_path = out_dir / "LICENSE-NOTICES.txt"
    notices_path.write_text(notices, encoding="utf-8")

    print(f"wrote {manifest_path}")
    print(f"wrote {sbom_path}")
    print(f"wrote {prov_path}")
    print(f"wrote {notices_path}")


def cmd_verify(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.is_file():
        _fail(f"manifest not found: {manifest_path}")
    verify_manifest(root, manifest_path)
    print("verify: OK")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model-Genome release integrity metadata")
    sub = parser.add_subparsers(dest="command", required=True)

    write_p = sub.add_parser("write", help="Hash dist artifacts and emit SBOM/provenance/notices")
    write_p.add_argument("--root", default="dist", help="Directory of release binaries (default: dist)")
    write_p.add_argument("--out-dir", default="dist/release-metadata", help="Output directory for metadata files")
    write_p.add_argument("--repo-root", default=".", help="Git repository root for provenance")
    write_p.add_argument(
        "--sbom-roots",
        default="model-genome,hatchling,pyinstaller",
        help="Comma-separated installed distributions to close for SBOM",
    )
    write_p.set_defaults(func=cmd_write)

    verify_p = sub.add_parser("verify", help="Verify dist artifacts against release-manifest.json")
    verify_p.add_argument("--root", default="dist", help="Directory that was hashed (default: dist)")
    verify_p.add_argument("--manifest", required=True, help="Path to release-manifest.json")
    verify_p.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()