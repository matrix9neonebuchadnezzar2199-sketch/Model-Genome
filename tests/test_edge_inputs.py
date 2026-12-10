"""Malformed / adversarial headers must degrade to findings or 400, never crash or over-read."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.compare import compare_models
from model_genome.scan.pipeline import analyze_path
from tests.fixtures.gguf_builder import write_gguf, write_minimal_gguf

_DEEP_NESTING = 200_000


def _write_safetensors(path: Path, header_text: str, payload: bytes = b"\x00" * 8) -> None:
    header = header_text.encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def _gguf_prefix(n_tensors: int, n_kv: int) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_kv)


@pytest.mark.parametrize(
    "blob",
    [
        pytest.param(None, id="truncated"),
        pytest.param(_gguf_prefix(0, 1) + struct.pack("<Q", 1 << 60), id="huge-key-length"),
        pytest.param(_gguf_prefix(0, 1) + struct.pack("<Q", 1) + b"k" + struct.pack("<I", 99), id="unknown-kv-type"),
    ],
)
def test_malformed_gguf_is_structure_anomaly(tmp_path: Path, blob: bytes | None) -> None:
    model = tmp_path / "bad.gguf"
    if blob is None:
        write_minimal_gguf(model)
        blob = model.read_bytes()[:40]
    model.write_bytes(blob)
    with pytest.raises(ValueError):
        GGUFFile(model)
    report = analyze_path(str(model))
    assert report.axes.security_assessment.value == "structure_anomaly"


def test_gguf_v2_is_accepted_and_other_versions_are_not(tmp_path: Path) -> None:
    v2 = tmp_path / "v2.gguf"
    write_gguf(v2, version=2, tensors=[])
    assert GGUFFile(v2).version == 2
    for version in (1, 4):
        path = tmp_path / f"v{version}.gguf"
        write_gguf(path, version=version, tensors=[])
        with pytest.raises(ValueError, match="unsupported"):
            GGUFFile(path)


def test_gguf_tensor_past_eof_is_not_hashed(tmp_path: Path) -> None:
    model = tmp_path / "over.gguf"
    name = b"blk.0.attn_output.weight"
    header = bytearray(_gguf_prefix(1, 0))
    header += struct.pack("<Q", len(name)) + name + struct.pack("<I", 2)
    header += struct.pack("<QQ", 1, 32 * 1_000_000) + struct.pack("<IQ", 8, 0)
    header += b"\x00" * ((32 - len(header) % 32) % 32)
    model.write_bytes(bytes(header) + b"\x00" * 34 * 4)
    report = analyze_path(str(model))
    assert report.axes.security_assessment.value == "structure_anomaly"
    assert all(row.get("name") != name.decode() for row in report.tensors_sample)


def test_safetensors_infinite_offset_and_deep_nesting(tmp_path: Path) -> None:
    inf = tmp_path / "inf.safetensors"
    _write_safetensors(inf, '{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,Infinity]}}')
    assert analyze_path(str(inf)).axes.security_assessment.value == "structure_anomaly"

    nested = "{" + '"a":' + "[" * _DEEP_NESTING + "]" * _DEEP_NESTING + "}"
    deep_a = tmp_path / "deep_a.safetensors"
    deep_b = tmp_path / "deep_b.safetensors"
    _write_safetensors(deep_a, nested)
    _write_safetensors(deep_b, nested)
    assert analyze_path(str(deep_a)).axes.security_assessment.value == "structure_anomaly"
    with pytest.raises(ValueError):
        compare_models(str(deep_a), str(deep_b))
    response = TestClient(app).post("/api/compare", json={"path_a": str(deep_a), "path_b": str(deep_b)})
    assert response.status_code == 400


def test_large_safetensors_header_is_not_anomaly(tmp_path: Path) -> None:
    names = [f"model.layers.{layer}.w{index}" for layer in range(200) for index in range(40)]
    tensors = {
        name: {"dtype": "F32", "shape": [1], "data_offsets": [4 * slot, 4 * slot + 4]}
        for slot, name in enumerate(names)
    }
    model = tmp_path / "big.safetensors"
    # 512KiB を超えるヘッダ（大規模 MoE シャード相当）。
    _write_safetensors(model, json.dumps(tensors) + " " * 300_000, b"\x00" * 4 * len(names))
    assert model.stat().st_size > 512 * 1024
    report = analyze_path(str(model))
    assert report.axes.security_assessment.value == "no_known_indicators"


def test_unmeasured_layers_have_null_refusal_projection(tmp_path: Path) -> None:
    model = tmp_path / "deep.gguf"
    write_minimal_gguf(model, extra_tensors=[("blk.1.ffn_up.weight", 32)])
    report = analyze_path(str(model))
    unmeasured = [row for row in report.layer_deltas if row.layer == 1]
    assert unmeasured and unmeasured[0].refusal_projection is None


def test_cors_rejects_foreign_origin() -> None:
    client = TestClient(app)
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    foreign = client.options("/api/analyze", headers={"Origin": "https://evil.example", **preflight})
    assert "access-control-allow-origin" not in foreign.headers
    local = client.options("/api/analyze", headers={"Origin": "http://127.0.0.1:8765", **preflight})
    assert local.headers.get("access-control-allow-origin") == "http://127.0.0.1:8765"


def test_cli_reports_input_error_without_traceback(tmp_path: Path) -> None:
    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    completed = subprocess.run(
        [sys.executable, "-m", "model_genome.cli", "--analyze", str(empty)],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert completed.returncode == 2
    assert "Traceback" not in completed.stderr
    assert "analyze failed" in completed.stderr
