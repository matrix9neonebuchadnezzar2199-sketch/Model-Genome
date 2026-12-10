from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.dna_diff import MAX_HASH_BYTES, MAX_SINGLE_TENSOR_BYTES, scan_lineage
from model_genome.scan.pipeline import analyze_path
from tests.fixtures.gguf_builder import write_minimal_gguf


def test_dna_exact_and_partial_transplant_percentages(tmp_path: Path):
    base_file = tmp_path / "base.gguf"
    write_minimal_gguf(
        base_file,
        tensor_name="blk.0.attn_output.weight",
        n_elems=32,
        extra_tensors=[
            ("blk.1.attn_output.weight", 32),
            ("blk.2.ffn_gate_inp.weight", 32),
            ("output.weight", 32),
        ],
    )
    gf = GGUFFile(base_file)
    hashes: dict[str, str] = {}
    with base_file.open("rb") as f:
        raw = f.read()
    for t in gf.tensors:
        rng = gf.tensor_byte_range(t)
        assert rng is not None
        hashes[t.name] = hashlib.blake2b(raw[rng[0] : rng[1]], digest_size=16).hexdigest()

    # Exact match -> 100.0%
    ref_db = {"models": {"demo/base": {"arch": "test", "tensors": 4, "bytes": len(raw), "repo": "demo/repo", "tensor_hashes": hashes}}, "bases": {}}
    res_exact = analyze_path(str(base_file), ref_db=ref_db)
    assert res_exact.dna_lineage.primary_match == "demo/base"
    assert res_exact.dna_lineage.primary_pct == 100.0
    assert res_exact.dna_lineage.top_candidates[0].method == "tensor_blake2b"

    # Partial transplant: mutate 1 residual hash in reference -> 75.0% base + 25.0% residual_patch
    hashes_mod = dict(hashes)
    hashes_mod["blk.0.attn_output.weight"] = "0" * 32
    ref_db_mod = {"models": {"demo/base": {"arch": "test", "tensors": 4, "bytes": len(raw), "repo": "demo/repo", "tensor_hashes": hashes_mod}}, "bases": {}}
    res_partial = analyze_path(str(base_file), ref_db=ref_db_mod)
    assert res_partial.dna_lineage.primary_pct == 75.0
    roles = {seg.role: seg.pct for seg in res_partial.dna_lineage.composition}
    assert roles["base"] == 75.0
    assert roles["residual_patch"] == 25.0


def test_api_version_and_no_fixture_endpoint():
    client = TestClient(app)
    vr = client.get("/api/version")
    assert vr.status_code == 200
    assert vr.json()["version"] == "1.2.5"

    removed = client.get("/api/fixture/qwen38fn?variant=orig")
    assert removed.status_code == 404


def test_security_audit_detects_added_custom_layer(tmp_path: Path):
    custom_file = tmp_path / "custom_layer.gguf"
    write_minimal_gguf(
        custom_file,
        tensor_name="blk.0.attn_output.weight",
        n_elems=32,
        extra_tensors=[
            ("blk.0.custom_adapter.lora_a.weight", 32),
            ("output.weight", 32),
        ],
    )
    res = analyze_path(str(custom_file), ref_db={"models": {}, "bases": {}})
    assert res.security_inspection.added_layers_status == "warning"
    assert res.security_inspection.added_patches_status == "detected"
    assert res.security_inspection.output_altering_status in ("detected", "warning")
    assert any(f.category == "added_layer" and f.status == "warning" for f in res.security_inspection.findings)


class _Tensor:
    def __init__(self, name: str, nbytes: int, type_name: str = "F32") -> None:
        self.name = name
        self.type_name = type_name
        self._nbytes = nbytes

    def expected_bytes(self) -> int:
        return self._nbytes


class _FakeGguf:
    def __init__(self, tensors: list[_Tensor], file_size: int) -> None:
        self.tensors = tensors
        self.file_size = file_size
        self.metadata = {"general.architecture": "test"}
        self.hashed: list[str] = []

    def effective_bytes(self, tensor: _Tensor) -> int:
        return tensor.expected_bytes()

    def blake2b_tensor(self, _mm, tensor: _Tensor) -> str:
        self.hashed.append(tensor.name)
        return "ab" * 16


def test_scan_lineage_budgets_huge_tensors_but_keeps_quant_bytes(tmp_path: Path) -> None:
    small_a = _Tensor("small.0", 1024, "F32")
    huge = _Tensor("huge.weight", MAX_HASH_BYTES, "Q4_K")
    small_b = _Tensor("small.1", 2048, "F32")
    total = 1024 + MAX_HASH_BYTES + 2048
    gf = _FakeGguf([small_a, huge, small_b], total)
    ref_db = {
        "models": {
            "demo/big": {
                "arch": "test",
                "tensors": 3,
                "bytes": total,
                "repo": "demo/repo",
                "expert_bytes": {"F32": 3072.0, "Q4_K": float(MAX_HASH_BYTES)},
            }
        },
        "bases": {},
    }
    _lineage, _samples, dna, notes = scan_lineage(tmp_path / "huge.gguf", None, gf, ref_db=ref_db)
    assert gf.hashed == ["small.0", "small.1"]
    assert dna.primary_match == "demo/big"
    assert dna.primary_pct == 100.0
    assert dna.method_summary == "quant_structure"
    assert any("64MiB" in note for note in notes)


def test_scan_lineage_hashes_medium_tensor_when_total_is_within_budget(tmp_path: Path) -> None:
    medium = _Tensor("medium.weight", MAX_SINGLE_TENSOR_BYTES + 1, "F32")
    gf = _FakeGguf([medium], MAX_SINGLE_TENSOR_BYTES + 1)
    _lineage, _samples, _dna, notes = scan_lineage(
        tmp_path / "medium.gguf",
        None,
        gf,
        ref_db={"models": {}, "bases": {}},
    )
    assert gf.hashed == ["medium.weight"]
    assert all("64MiB" not in note for note in notes)


def test_scan_lineage_stops_hashing_at_byte_budget(tmp_path: Path) -> None:
    tensors = [_Tensor(f"t{i}", MAX_SINGLE_TENSOR_BYTES, "F32") for i in range(8)]
    tensors.append(_Tensor("t8", MAX_SINGLE_TENSOR_BYTES, "Q4_K"))
    total = 9 * MAX_SINGLE_TENSOR_BYTES
    gf = _FakeGguf(tensors, total)
    ref_db = {
        "models": {
            "demo/budget": {
                "arch": "test",
                "tensors": 9,
                "bytes": total,
                "repo": "demo/repo",
                "expert_bytes": {
                    "F32": float(8 * MAX_SINGLE_TENSOR_BYTES),
                    "Q4_K": float(MAX_SINGLE_TENSOR_BYTES),
                },
            }
        },
        "bases": {},
    }
    _lineage, _samples, dna, notes = scan_lineage(tmp_path / "budget.gguf", None, gf, ref_db=ref_db)
    assert gf.hashed == [f"t{i}" for i in range(8)]
    assert dna.primary_pct == 100.0
    assert any("64MiB" in note for note in notes)
