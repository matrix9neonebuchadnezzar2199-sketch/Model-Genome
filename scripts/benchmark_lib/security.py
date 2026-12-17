"""Benchmark fixture path and naming guards."""
from __future__ import annotations

import re
from pathlib import Path

_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_ALLOWED_SIDECARS = frozenset({"Modelfile", "tokenizer_config.json"})


def validate_fixture_slug(fixture_id: str) -> None:
    if not _SLUG_RE.fullmatch(fixture_id):
        raise ValueError(f"fixture id must be safe ASCII slug: {fixture_id!r}")


def validate_sidecar_map(sidecar: object, *, fixture_id: str) -> None:
    if sidecar is None:
        return
    if not isinstance(sidecar, dict):
        raise ValueError(f"{fixture_id}: sidecar must be an object")
    for name in sidecar:
        if name not in _ALLOWED_SIDECARS:
            raise ValueError(f"{fixture_id}: forbidden sidecar name {name!r}")


def validate_fixture_specs(fixtures: dict[str, dict]) -> None:
    for fixture_id, spec in fixtures.items():
        validate_fixture_slug(fixture_id)
        if not isinstance(spec, dict):
            raise ValueError(f"{fixture_id}: spec must be object")
        validate_sidecar_map(spec.get("sidecar"), fixture_id=fixture_id)


def resolve_fixture_index_path(manifest_path: Path, fixture_index: str) -> Path:
    name = Path(fixture_index)
    if name.name != fixture_index or name.anchor or ".." in Path(fixture_index).parts:
        raise ValueError("fixture_index must be a bare sibling filename")
    resolved = (manifest_path.parent / fixture_index).resolve()
    if resolved.parent != manifest_path.parent.resolve():
        raise ValueError("fixture_index must resolve beside manifest")
    return resolved


def fixture_work_dir(work_root: Path, fixture_id: str) -> Path:
    validate_fixture_slug(fixture_id)
    root = work_root.resolve()
    out = (root / fixture_id).resolve()
    if out.parent != root:
        raise ValueError("fixture path escapes work root")
    return out