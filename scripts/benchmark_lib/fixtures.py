"""Materialize synthetic benchmark fixtures (no real weights, no live network)."""

from __future__ import annotations

import collections
import json
import pickle
import struct
import zipfile
from pathlib import Path
from typing import Any

from model_genome.guard.pickle_scan import MAX_ZIP_ENTRIES
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.pipeline import analyze_path
from model_genome.schema.report import SecurityAssessment

from benchmark_lib.gguf_builder import default_q8_tensor, write_gguf
from benchmark_lib.security import (
    fixture_work_dir,
    validate_fixture_specs,
    validate_sidecar_map,
)

_ALLOWED_SIDECARS = frozenset({"Modelfile", "tokenizer_config.json"})


def _write_safetensors(path: Path) -> None:
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")


def _apply_sidecars(base_dir: Path, sidecar: dict[str, str] | None) -> None:
    validate_sidecar_map(sidecar, fixture_id=base_dir.name)
    if not sidecar:
        return
    for name, text in sidecar.items():
        (base_dir / name).write_text(text, encoding="utf-8")


def _assert_gguf_bounds(path: Path) -> None:
    gf = GGUFFile(path)
    if not gf.tensors:
        raise ValueError("GGUF has no tensors")
    for tensor in gf.tensors:
        if tensor.elements < 1:
            raise ValueError(f"tensor {tensor.name} has invalid element count")
    report = analyze_path(str(path))
    if report.axes.security_assessment == SecurityAssessment.structure_anomaly:
        raise ValueError("structure_anomaly on synthetic GGUF")


def write_benchmark_gguf(
    path: Path,
    *,
    metadata: dict[str, str | list[str]] | None = None,
    chat_template: str | None = None,
) -> None:
    """Merge metadata + optional chat_template; always one valid Q8_0 tensor."""
    meta = dict(metadata or {})
    meta.setdefault("general.architecture", "bench")
    if chat_template is not None:
        meta["tokenizer.chat_template"] = chat_template
    write_gguf(path, metadata=meta, tensors=[default_q8_tensor()])
    _assert_gguf_bounds(path)


def materialize_fixture(spec: dict[str, Any], work_root: Path, fixture_id: str) -> dict[str, str]:
    """Write fixture files under work_root/fixture_id; return runner path(s)."""
    kind = spec.get("kind")
    if not kind:
        raise ValueError(f"{fixture_id}: missing kind")
    out_dir = fixture_work_dir(work_root, fixture_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "gguf":
        path = out_dir / "model.gguf"
        write_benchmark_gguf(
            path,
            metadata=spec.get("metadata"),
            chat_template=spec.get("chat_template"),
        )
        _apply_sidecars(out_dir, spec.get("sidecar"))
        return {"path": "model.gguf"}
    if kind == "safetensors":
        path = out_dir / "model.safetensors"
        _write_safetensors(path)
        _apply_sidecars(out_dir, spec.get("sidecar"))
        return {"path": "model.safetensors"}
    if kind == "zip_pickle":
        path = out_dir / "archive.pt"
        mode = spec.get("mode", "benign")
        if mode == "benign":
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(
                    "data.pkl",
                    pickle.dumps(collections.OrderedDict(seed=1), protocol=2),
                )
        elif mode == "bad_zip":
            path.write_bytes(b"PK\x03\x04" + b"\xff" * 64)
        elif mode == "many_zip_entries":
            with zipfile.ZipFile(path, "w") as archive:
                for index in range(MAX_ZIP_ENTRIES + 5):
                    archive.writestr(f"e{index}.txt", b"x")
        elif mode == "broken_pickle":
            path.write_bytes(b"\x80\x03not_a_valid_pickle_stream")
        else:
            raise ValueError(f"{fixture_id}: unknown zip_pickle mode {mode}")
        return {"path": "archive.pt"}
    if kind == "compare_gguf":
        left = out_dir / "left.gguf"
        right = out_dir / "right.gguf"
        left_spec = spec.get("left", {})
        right_spec = spec.get("right", {})
        write_benchmark_gguf(left, chat_template=left_spec.get("chat_template"))
        write_benchmark_gguf(right, chat_template=right_spec.get("chat_template"))
        _apply_sidecars(out_dir, spec.get("sidecar"))
        return {"path_a": "left.gguf", "path_b": "right.gguf"}
    raise ValueError(f"{fixture_id}: unsupported kind {kind}")


def resolve_runner_path(work_root: Path, fixture_id: str, rel: str) -> Path:
    base = fixture_work_dir(work_root, fixture_id)
    target = (base / rel).resolve()
    if target.parent != base.resolve():
        raise ValueError("runner path escapes fixture dir")
    return target


def load_fixture_index(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    fixtures = raw.get("fixtures")
    if not isinstance(fixtures, dict):
        raise ValueError("fixtures.json must contain object 'fixtures'")
    validate_fixture_specs(fixtures)
    return fixtures