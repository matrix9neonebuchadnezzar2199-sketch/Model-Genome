"""v1.1.3 regression: latest ggml types and structure inference for unknown quant type ids."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from model_genome.parsers.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, GGUFFile, TensorInfo
from model_genome.scan.compare import compare_models
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.security import run_security_guard
from tests.fixtures.gguf_builder import q8_0_block, write_gguf, write_minimal_gguf

_Q8_0 = 8
# ggml.h に存在しない将来型を想定した ID。256 要素を 70B に詰める 2.1875bpw のブロック型として振る舞わせる。
_UNKNOWN = 99
_UNKNOWN_BLOCK_ELEMS = 256
_UNKNOWN_BLOCK_BYTES = 70


def _payload(nbytes: int, seed: int) -> bytes:
    """Deterministic non-zero bytes so padding and payload are distinguishable in hashes."""
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        out += hashlib.blake2b(f"{seed}:{counter}".encode(), digest_size=64).digest()
        counter += 1
    return bytes(out[:nbytes])


def _unknown_tensor(name: str, rows: int, seed: int) -> tuple[str, list[int], int, bytes]:
    payload = _payload(rows * _UNKNOWN_BLOCK_BYTES, seed)
    return (name, [_UNKNOWN_BLOCK_ELEMS, rows], _UNKNOWN, payload)


def _q8_tensor(name: str, n_blocks: int, seed: int) -> tuple[str, list[int], int, bytes]:
    blocks = b"".join(q8_0_block(bytes([(seed + i) % 251]) * 32) for i in range(n_blocks))
    return (name, [32, n_blocks], _Q8_0, blocks)


def _unknown_model_tensors() -> list[tuple[str, list[int], int, bytes]]:
    # 33 / 41 / 37 ブロックはどれも 32B 境界に揃わないので、各テンソルの後ろにゼロ埋めが入る。
    return [
        _q8_tensor("token_embd.weight", 4, 1),
        _unknown_tensor("blk.0.attn_q.weight", 33, 2),
        _unknown_tensor("blk.0.ffn_down.weight", 41, 3),
        _q8_tensor("blk.0.attn_norm.weight", 2, 4),
        _unknown_tensor("output.weight", 37, 5),
    ]


def _write_unknown_model(path: Path) -> list[tuple[str, list[int], int, bytes]]:
    tensors = _unknown_model_tensors()
    write_gguf(path, tensors=tensors, pad_tensors=True)
    return tensors


# --- official latest ggml types --------------------------------------------


def test_latest_official_ggml_types_match_ggml_h() -> None:
    # ggml.h の enum と ggml-common.h の static_assert / gguf-py GGML_QUANT_SIZES で照合した値。
    expected = {
        34: ("TQ1_0", (256, 54)),
        35: ("TQ2_0", (256, 66)),
        39: ("MXFP4", (32, 17)),
        40: ("NVFP4", (64, 36)),
        41: ("Q1_0", (128, 18)),
        42: ("Q2_0", (64, 18)),
        43: ("F8_E4M3", (1, 1)),
    }
    for type_id, (name, geometry) in expected.items():
        assert GGML_TYPES[type_id] == name
        assert BLOCK_GEOMETRY[name] == geometry
    # GGUF から除去された再配置型の番号は登録しない（推測で埋めない）。
    for removed in (4, 5, 31, 32, 33, 36, 37, 38):
        assert removed not in GGML_TYPES
    assert TensorInfo("mx", [2880, 2880], 39, "MXFP4", 0).expected_bytes() == 2880 * 2880 // 32 * 17
    assert TensorInfo("nv", [64, 3], 40, "NVFP4", 0).expected_bytes() == 3 * 36


def test_known_type_model_has_no_inference(tmp_path: Path) -> None:
    model = tmp_path / "known.gguf"
    write_minimal_gguf(model, extra_tensors=[("blk.1.ffn_down.weight", 64)])
    gf = GGUFFile(model)
    assert gf.validate_bounds() == []
    assert gf.inferred_types == []
    assert gf.inferred_type_notes() == []
    assert all(t.inferred_bytes is None for t in gf.tensors)


# --- inference success -----------------------------------------------------


def test_unknown_type_geometry_is_inferred_exactly(tmp_path: Path) -> None:
    model = tmp_path / "future.gguf"
    tensors = _write_unknown_model(model)
    gf = GGUFFile(model)
    assert gf.validate_bounds() == []
    assert gf.overlap_warnings() == []
    assert len(gf.inferred_types) == 1
    geometry = gf.inferred_types[0]
    assert geometry.type_name == "type99"
    assert geometry.tensor_count == 3
    assert (geometry.block_elems, geometry.block_bytes) == (_UNKNOWN_BLOCK_ELEMS, _UNKNOWN_BLOCK_BYTES)
    assert geometry.bits_per_weight == pytest.approx(2.1875)
    blob = model.read_bytes()
    payloads = {name: payload for name, _shape, _type_id, payload in tensors}
    for t in gf.tensors:
        start, end = gf.tensor_byte_range(t)
        # パディングを含めない本体スパンを返すこと（既知型と同じ厳密さ）。
        assert blob[start:end] == payloads[t.name]
        assert gf.effective_bytes(t) == len(payloads[t.name])
    notes = gf.inferred_type_notes()
    assert notes == ["未知の量子化型 type99 をオフセット構造から動的推論 (3 本, 約 2.19 bpw, ブロック 256 要素 / 70 B)"]


def test_unknown_type_model_stage1_and_stage2_complete(tmp_path: Path) -> None:
    model = tmp_path / "future.gguf"
    tensors = _write_unknown_model(model)
    assessment, notes = run_security_guard(model, None)
    assert assessment.value == "no_known_indicators"
    assert any("未知の量子化型 type99" in note for note in notes)

    stage1 = analyze_path(str(model), ref_db={"models": {}, "bases": {}})
    assert stage1.axes.security_assessment.value == "no_known_indicators"
    assert stage1.dna_lineage.method_summary != "aborted_structure_anomaly"
    assert stage1.metadata["quant_hist"]["type99"] == 3
    assert any("未知の量子化型 type99" in note for note in stage1.notes)

    stage2 = analyze_path(str(model), ref_db={"models": {}, "bases": {}}, deep_verify=True)
    assert stage2.analysis_stage == "stage2_full"
    assert stage2.axes.coverage.value == "full_tensors"
    assert stage2.axes.security_assessment.value == "no_known_indicators"
    hashed = {row["name"]: row["blake2b"] for row in stage2.tensors_sample}
    for name, _shape, type_id, payload in tensors:
        if type_id == _UNKNOWN:
            assert hashed[name] == hashlib.blake2b(payload, digest_size=16).hexdigest()
    blocks = {node.id: node for node in stage2.flow}
    assert "type99" in blocks["head"].quant_summary


def test_unknown_type_quant_bytes_feed_structure_match(tmp_path: Path) -> None:
    model = tmp_path / "future.gguf"
    tensors = _write_unknown_model(model)
    unknown_bytes = sum(len(p) for _n, _s, type_id, p in tensors if type_id == _UNKNOWN)
    q8_bytes = sum(len(p) for _n, _s, type_id, p in tensors if type_id == _Q8_0)
    ref_db = {
        "models": {
            "demo/future": {
                "arch": "test",
                "tensors": len(tensors),
                "bytes": model.stat().st_size,
                "expert_bytes": {"type99": float(unknown_bytes), "Q8_0": float(q8_bytes)},
            }
        },
        "bases": {},
    }
    report = analyze_path(str(model), ref_db=ref_db)
    assert report.dna_lineage.method_summary == "quant_structure"
    assert report.dna_lineage.primary_match == "demo/future"
    assert report.dna_lineage.primary_pct == pytest.approx(100.0)


@pytest.mark.parametrize("mode", ["stage1", "stage2_full"])
def test_unknown_type_two_model_compare(tmp_path: Path, mode: str) -> None:
    model_a = tmp_path / "a.gguf"
    model_b = tmp_path / "b.gguf"
    model_c = tmp_path / "c.gguf"
    tensors = _write_unknown_model(model_a)
    write_gguf(model_b, tensors=tensors, pad_tensors=True)
    changed = list(tensors)
    name, shape, type_id, payload = changed[2]
    changed[2] = (name, shape, type_id, bytes([payload[0] ^ 0xFF]) + payload[1:])
    write_gguf(model_c, tensors=changed, pad_tensors=True)

    same = compare_models(str(model_a), str(model_b), mode=mode)
    assert same.identical_tensors == len(tensors)
    assert same.modified_tensors == 0
    assert any("未知の量子化型 type99" in note for note in same.notes)

    diff = compare_models(str(model_a), str(model_c), mode=mode)
    assert diff.modified_tensors == 1
    assert [row.name for row in diff.modified_sample] == ["blk.0.ffn_down.weight"]


def test_row_overhead_unknown_type_uses_tolerant_density(tmp_path: Path) -> None:
    # 行ごとに 4B のスケールを持つ型は ne0 ごとに密度が僅かに違い、単一ブロック表では表せない。
    def row_tensor(name: str, ne0: int, rows: int, seed: int) -> tuple[str, list[int], int, bytes]:
        row_bytes = 4 + ne0 // _UNKNOWN_BLOCK_ELEMS * _UNKNOWN_BLOCK_BYTES
        return (name, [ne0, rows], _UNKNOWN, _payload(row_bytes * rows, seed))

    model = tmp_path / "rows.gguf"
    write_gguf(
        model,
        tensors=[
            row_tensor("blk.0.attn_q.weight", 512, 40, 1),
            row_tensor("blk.0.ffn_down.weight", 1024, 20, 2),
            row_tensor("output.weight", 768, 30, 3),
        ],
        pad_tensors=True,
    )
    gf = GGUFFile(model)
    assert gf.validate_bounds() == []
    geometry = gf.inferred_types[0]
    assert geometry.block_elems is None
    assert 2.1 < geometry.bits_per_weight < 2.3
    assert "ブロック" not in gf.inferred_type_notes()[0]
    assert analyze_path(str(model), deep_verify=True).axes.security_assessment.value == "no_known_indicators"


# --- corruption detection ---------------------------------------------------


def test_truncated_unknown_tail_is_structure_anomaly(tmp_path: Path) -> None:
    model = tmp_path / "cut.gguf"
    _write_unknown_model(model)
    blob = model.read_bytes()
    # 末尾テンソル（37 ブロック = 2590B）の途中で切れたダウンロード。拡張子は .gguf のまま。
    model.write_bytes(blob[: len(blob) - 1200])
    gf = GGUFFile(model)
    issues = gf.validate_bounds()
    assert any("unknown-type tensor truncated: output.weight" in issue for issue in issues)
    assert gf.tensor_byte_range(next(t for t in gf.tensors if t.name == "output.weight")) is None
    report = analyze_path(str(model))
    assert report.axes.security_assessment.value == "structure_anomaly"
    assert report.dna_lineage.method_summary == "aborted_structure_anomaly"


def test_slightly_truncated_unknown_tail_is_detected_with_exact_geometry(tmp_path: Path) -> None:
    model = tmp_path / "cut_small.gguf"
    _write_unknown_model(model)
    blob = model.read_bytes()
    # パディング 2B + 本体 60B だけ欠けても、中間テンソルで厳密に決まったブロック長から検出できる。
    model.write_bytes(blob[: len(blob) - 62])
    issues = GGUFFile(model).validate_bounds()
    assert any("unknown-type tensor truncated" in issue for issue in issues)


def test_unknown_type_density_contradiction_is_structure_anomaly(tmp_path: Path) -> None:
    tensors = _unknown_model_tensors()
    name, shape, type_id, payload = tensors[1]
    # 宣言形状は 33 ブロックのまま実体を 2 倍にし、次のオフセットを不自然に遠ざける（改ざん・挿入）。
    tensors[1] = (name, shape, type_id, payload + _payload(len(payload), 9))
    model = tmp_path / "forged.gguf"
    write_gguf(model, tensors=tensors, pad_tensors=True)
    issues = GGUFFile(model).validate_bounds()
    assert any("unknown-type density mismatch: type99" in issue for issue in issues)
    report = analyze_path(str(model))
    assert report.axes.security_assessment.value == "structure_anomaly"


def test_implausible_lone_unknown_tensor_is_anomaly(tmp_path: Path) -> None:
    model = tmp_path / "lone.gguf"
    write_gguf(
        model,
        tensors=[
            ("blk.0.attn_q.weight", [32], _UNKNOWN, _payload(4096, 1)),
            _q8_tensor("output.weight", 2, 2),
        ],
        pad_tensors=True,
    )
    issues = GGUFFile(model).validate_bounds()
    assert any("unknown-type density implausible: type99" in issue for issue in issues)


def test_misaligned_and_past_eof_unknown_offsets_are_anomalies(tmp_path: Path) -> None:
    misaligned = tmp_path / "misaligned.gguf"
    # 34B の Q8_0 の直後にパディング無しで未知型を置くと、オフセットが 32B 境界から外れる。
    write_gguf(misaligned, tensors=[_q8_tensor("a.weight", 1, 1), _unknown_tensor("b.weight", 33, 2)])
    assert any("unknown-type tensor misaligned: b.weight" in i for i in GGUFFile(misaligned).validate_bounds())

    past_eof = tmp_path / "past_eof.gguf"
    write_gguf(past_eof, tensors=[_q8_tensor("a.weight", 1, 1), _unknown_tensor("b.weight", 33, 2)], pad_tensors=True)
    blob = past_eof.read_bytes()
    # b.weight のオフセット (64) ちょうどで切ると、データ開始位置がファイル末尾に一致する。
    past_eof.write_bytes(blob[: len(blob) - 33 * _UNKNOWN_BLOCK_BYTES - 26])
    assert any("unknown-type tensor past EOF: b.weight" in i for i in GGUFFile(past_eof).validate_bounds())


def test_duplicate_unknown_offset_is_anomaly(tmp_path: Path) -> None:
    model = tmp_path / "dup.gguf"
    _write_unknown_model(model)
    blob = bytearray(model.read_bytes())
    # 2 本目の未知型テンソルの offset を 1 本目と同じ値に書き換える。
    gf = GGUFFile(model)
    first = next(t for t in gf.tensors if t.name == "blk.0.attn_q.weight")
    second = next(t for t in gf.tensors if t.name == "blk.0.ffn_down.weight")
    marker = struct.pack("<IQ", _UNKNOWN, second.offset)
    position = bytes(blob).index(marker)
    blob[position : position + len(marker)] = struct.pack("<IQ", _UNKNOWN, first.offset)
    model.write_bytes(bytes(blob))
    issues = GGUFFile(model).validate_bounds()
    assert any("duplicate tensor offset" in issue for issue in issues)
    assert any("no payload span" in issue for issue in issues)


def test_part_extension_with_unknown_type_stays_anomaly(tmp_path: Path) -> None:
    model = tmp_path / "future.gguf.part"
    _write_unknown_model(model)
    issues = GGUFFile(model).validate_bounds()
    assert "incomplete download extension (.part)" in issues
    assert analyze_path(str(model)).axes.security_assessment.value == "structure_anomaly"
