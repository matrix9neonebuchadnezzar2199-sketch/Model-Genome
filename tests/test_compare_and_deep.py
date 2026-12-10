"""Deep block details, multi-layer MoE, Safetensors custom layers, and static compare."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.pipeline import analyze_path
from tests.fixtures.gguf_builder import write_minimal_gguf

# 比較で「1 本だけ改変」と「B にだけ追加」を分けるための固定名。
MODIFIED_TENSOR = "blk.0.attn_output.weight"
ADDED_TENSOR = "blk.1.ple_custom_gate.weight"
_SHARED_EXTRAS: list[tuple[str, int]] = [
    ("blk.0.ffn_up.weight", 32),
    ("output.weight", 32),
]
_FLOW_IDS = ("embed", "ple", "blocks", "norm", "head")
_VALID_BLOCK_IDS = frozenset(_FLOW_IDS)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file without altering it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mutate_tensor_payload(path: Path, tensor_name: str) -> None:
    """Flip one payload byte so blake2b changes while GGUF geometry stays valid.

    Args:
        path: GGUF file written by ``write_minimal_gguf``.
        tensor_name: Tensor whose first payload byte is inverted.

    Raises:
        AssertionError: The named tensor has no readable payload span.
    """
    parsed = GGUFFile(path)
    target = next(tensor for tensor in parsed.tensors if tensor.name == tensor_name)
    byte_range = parsed.tensor_byte_range(target)
    if byte_range is None:
        raise AssertionError(f"no payload range for {tensor_name}")
    start, end = byte_range
    if end <= start:
        raise AssertionError(f"empty payload for {tensor_name}")
    blob = bytearray(path.read_bytes())
    # 量子化ブロックの形状は維持したまま、ハッシュだけ分岐させる。
    blob[start] ^= 0x5A
    path.write_bytes(bytes(blob))


def build_compare_pair(directory: Path) -> tuple[Path, Path]:
    """Write a base GGUF and a copy with one mutated tensor plus one added tensor.

    Args:
        directory: Directory that receives ``base.gguf`` and ``patched.gguf``.

    Returns:
        Paths of the unchanged base and the modified copy.
    """
    base = directory / "base.gguf"
    patched = directory / "patched.gguf"
    write_minimal_gguf(
        base,
        tensor_name=MODIFIED_TENSOR,
        n_elems=32,
        extra_tensors=list(_SHARED_EXTRAS),
    )
    write_minimal_gguf(
        patched,
        tensor_name=MODIFIED_TENSOR,
        n_elems=32,
        extra_tensors=[*_SHARED_EXTRAS, (ADDED_TENSOR, 32)],
    )
    mutate_tensor_payload(patched, MODIFIED_TENSOR)
    return base, patched


def build_deep_gguf(path: Path) -> None:
    """Synthetic GGUF covering embed, two block layers, final norm, and LM head."""
    write_minimal_gguf(
        path,
        tensor_name="token_embd.weight",
        n_elems=32,
        extra_tensors=[
            ("blk.0.attn_output.weight", 32),
            ("blk.1.attn_output.weight", 32),
            ("output_norm.weight", 32),
            ("output.weight", 32),
        ],
    )


def build_two_layer_moe(path: Path) -> None:
    """Two Q8_0 ``ffn_gate_inp.weight`` layers so expert sampling spans both."""
    write_minimal_gguf(
        path,
        tensor_name="blk.0.ffn_gate_inp.weight",
        n_elems=32,
        extra_tensors=[("blk.1.ffn_gate_inp.weight", 32)],
    )


def build_custom_safetensors(path: Path) -> None:
    """Minimal safetensors: one standard tensor and ``custom_inject.weight``.

    ``custom_inject.weight`` matches none of the standard name fragments, so the
    security audit must warn. Offsets stay inside the 8-byte payload.
    """
    header_obj = {
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [0, 4],
        },
        "custom_inject.weight": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [4, 8],
        },
    }
    header = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)


def run_compare_cli(path_a: Path, path_b: Path) -> dict:
    """Run ``python -m model_genome.cli --compare`` and parse stdout as JSON.

    Args:
        path_a: Model A.
        path_b: Model B.

    Returns:
        Decoded ``ModelCompareResult``.

    Raises:
        AssertionError: The process did not exit 0 or stdout was not JSON.
    """
    env = os.environ.copy()
    # Windows のコンソールコードページだと日本語ノートが JSON を壊す。
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-m", "model_genome.cli", "--compare", str(path_a), str(path_b)],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr or completed.stdout)
    try:
        parsed = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(completed.stdout) from exc
    if not isinstance(parsed, dict):
        raise AssertionError("compare CLI did not print a JSON object")
    return parsed


def test_deep_block_details_and_layer_deltas(tmp_path: Path) -> None:
    model = tmp_path / "deep.gguf"
    build_deep_gguf(model)
    result = analyze_path(str(model))
    assert [node.id for node in result.flow] == list(_FLOW_IDS)
    by_id = {node.id: node for node in result.flow}
    for block_id in _FLOW_IDS:
        node = by_id[block_id]
        assert isinstance(node.tensor_count, int)
        assert node.summary
    assert by_id["embed"].tensor_count >= 1
    assert by_id["blocks"].tensor_count >= 2
    assert by_id["norm"].tensor_count >= 1
    assert by_id["head"].tensor_count >= 1
    assert by_id["ple"].tensor_count == 0
    assert {item.layer for item in result.layer_deltas} == {0, 1}
    for item in result.layer_deltas:
        assert item.block_id == "blocks"
        assert item.tensor_count >= 1
        assert item.sample_tensors


def test_multi_layer_moe_experts(tmp_path: Path) -> None:
    model = tmp_path / "moe.gguf"
    build_two_layer_moe(model)
    result = analyze_path(str(model))
    assert result.expert_summary.sampled_layers == [0, 1]
    assert {cell.layer for cell in result.experts} == {0, 1}
    assert result.experts
    for cell in result.experts:
        assert cell.anchor_tokens
        assert cell.quant_type == "Q8_0"
        assert cell.block_id == "blocks"
    high = sum(1 for cell in result.experts if cell.output_impact == "high")
    assert result.expert_summary.high_impact_count == high


def test_safetensors_custom_layer_warning(tmp_path: Path) -> None:
    model = tmp_path / "inject.safetensors"
    build_custom_safetensors(model)
    result = analyze_path(str(model))
    assert result.security_inspection.added_layers_status == "warning"
    assert result.metadata["tensor_count"] == 2
    assert any(
        finding.category == "added_layer" and finding.status == "warning"
        for finding in result.security_inspection.findings
    )


def test_two_model_static_compare_api_and_cli(tmp_path: Path) -> None:
    base, patched = build_compare_pair(tmp_path)
    digest_before = {path.name: file_sha256(path) for path in (base, patched)}
    client = TestClient(app)

    missing = client.post(
        "/api/compare",
        json={"path_a": str(base), "path_b": str(tmp_path / "absent.gguf")},
    )
    assert missing.status_code == 400
    assert "file not found" in missing.json()["detail"]

    response = client.post(
        "/api/compare",
        json={"path_a": str(base), "path_b": str(patched)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["identical_tensors"] == 2
    assert body["modified_tensors"] == 1
    assert body["common_tensors"] == body["identical_tensors"] + body["modified_tensors"]
    assert body["added_in_b"] == [ADDED_TENSOR]
    assert body["removed_in_b"] == []
    assert body["output_altering_changes"] == [MODIFIED_TENSOR]
    layers = {item["layer"]: item for item in body["layer_diffs"]}
    assert 0 in layers and 1 in layers
    assert layers[0]["block_id"] == "blocks"
    assert layers[0]["modified_tensors"] >= 1
    assert ADDED_TENSOR in layers[1]["sample_tensors"]
    assert any("SHA-256" in note and "不変" in note for note in body["notes"])
    assert digest_before == {path.name: file_sha256(path) for path in (base, patched)}

    cli_body = run_compare_cli(base, patched)
    assert cli_body["modified_tensors"] == 1
    assert cli_body["identical_tensors"] == 2
    assert cli_body["added_in_b"] == [ADDED_TENSOR]
    assert cli_body["output_altering_changes"] == [MODIFIED_TENSOR]
    assert cli_body["layer_diffs"]
    assert digest_before == {path.name: file_sha256(path) for path in (base, patched)}


def test_findings_have_target_block_id(tmp_path: Path) -> None:
    model = tmp_path / "deep.gguf"
    build_deep_gguf(model)
    report = analyze_path(str(model))
    findings = report.security_inspection.findings
    assert findings
    for finding in findings:
        assert finding.target_block_id in _VALID_BLOCK_IDS, (
            finding.category,
            finding.target_block_id,
        )
