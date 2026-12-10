"""v1.1.5 regression: pickle opcodes, split GGUF, NaN-safe JSON, IQ4_NL / vocab / refusal calibration, local-only API."""
from __future__ import annotations

import collections
import io
import json
import math
import mmap
import os
import pickle
import random
import struct
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.guard.pickle_scan import classify_global, scan_pickle_bytes
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.gguf_shard import discover_shard_siblings, missing_shard_siblings
from model_genome.parsers.shard_set import MergedTensors
from model_genome.paths import is_network_path, resolve_model_path
from model_genome.scan.compare import compare_models
from model_genome.scan.dequant import (
    KVALUES_IQ4NL,
    bytes_for_row_prefix,
    dequant_iq4_nl,
    dequant_row,
)
from model_genome.scan.dna_diff import MAX_HASH_BYTES, scan_lineage
from model_genome.scan.patch_probes import projection_floor, scan_patches_by_layer
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.security import detect_format, run_security_guard
from model_genome.scan.security_audit import STANDARD_TENSOR_RE, build_security_inspection
from model_genome.scan.vocab_probe import _BYTE_DECODER, build_token_centroid, match_token_ids
from model_genome.schema.report import (
    Capability,
    Coverage,
    DnaLineageResult,
    FiveAxisReport,
    InspectionJobResult,
    LayerDeltaItem,
    LineageIdentification,
    PatchFindings,
    SecurityAssessment,
)
from tests.fixtures.gguf_builder import q8_0_block, write_gguf

_F32 = 0
_Q4_1 = 3
_Q8_0 = 8
_IQ4_NL = 20


@contextmanager
def mapped(path: Path) -> Iterator[mmap.mmap]:
    with path.open("rb") as handle:
        view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            yield view
        finally:
            view.close()


def _f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


@pytest.fixture
def models_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(root))
    return root


# --- C1: pickle opcodes ------------------------------------------------------


def test_inst_opcode_is_detected() -> None:
    # protocol 0 の INST は GLOBAL + 呼び出しを 1 命令で行う。旧スキャナは素通しだった。
    payload = b"(S'calc'\nios\nsystem\n."
    result = scan_pickle_bytes(payload)
    assert not result.ok
    assert any("INST dangerous global os.system" in hit for hit in result.hits)


def test_scan_continues_after_stop_into_concatenated_pickle() -> None:
    benign = pickle.dumps({"ok": 1}, protocol=2)
    evil = b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00idt\x85R."
    result = scan_pickle_bytes(benign + evil)
    assert result.pickles == 2
    assert any(hit.startswith("pickle#2:") and "posix.system" in hit for hit in result.hits)


def test_stack_global_is_resolved_against_allowlist() -> None:
    safe = pickle.dumps(collections.OrderedDict(a=1), protocol=4)
    assert scan_pickle_bytes(safe).ok
    evil = b"\x80\x04\x8c\x08builtins\x94\x8c\x04eval\x94\x93\x8c\x011\x85R."
    result = scan_pickle_bytes(evil)
    assert not result.ok
    assert any("STACK_GLOBAL dangerous global builtins.eval" in hit for hit in result.hits)


def test_module_boundary_does_not_flag_substring() -> None:
    # 旧正規表現は "os" が "container" / "cosine" に部分一致して危険扱いしていた。
    assert classify_global("container.box", "Box") == "non-allowlisted global container.box.Box"
    assert classify_global("os.path", "join") == "dangerous global os.path.join"
    assert classify_global("collections", "OrderedDict") is None
    assert classify_global("torch._utils", "_rebuild_tensor_v2") is None


def test_legacy_torch_stream_with_raw_storage_is_not_flagged() -> None:
    # 旧 torch.save: magic / protocol / sys_info の pickle 群の後に生の float バイトが続く。
    stream = pickle.dumps(0x1950A86A20F9469CFC6C, protocol=2) + pickle.dumps(1001, protocol=2)
    stream += pickle.dumps({"little_endian": True}, protocol=2)
    stream += _f32([random.Random(3).uniform(-1, 1) for _ in range(256)])
    result = scan_pickle_bytes(stream)
    assert result.ok, result.hits
    assert result.pickles >= 3


def test_protocol0_pickle_file_detected_by_security_guard(tmp_path: Path) -> None:
    model = tmp_path / "evil.pkl"
    model.write_bytes(b"cos\nsystem\n(S'echo pwned'\ntR.")
    assert detect_format(model, model.read_bytes()[:16]) == "pickle_legacy"
    assessment, notes = run_security_guard(model, None)
    assert assessment == SecurityAssessment.malicious_opcode_detected
    assert any("os.system" in note for note in notes)
    report = analyze_path(str(model))
    assert report.axes.security_assessment == SecurityAssessment.malicious_opcode_detected
    assert report.job["status"] == "failed"


def test_zip_container_pkl_members_are_scanned(tmp_path: Path) -> None:
    evil = tmp_path / "evil.pt"
    with zipfile.ZipFile(evil, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/data.pkl", b"\x80\x02cnt\nsystem\nX\x01\x00\x00\x00x\x85R.")
        archive.writestr("archive/data/0", b"\x00" * 16)
    assessment, notes = run_security_guard(evil, None)
    assert assessment == SecurityAssessment.malicious_opcode_detected
    assert any("archive/data.pkl" in note and "nt.system" in note for note in notes)

    benign = tmp_path / "benign.pt"
    with zipfile.ZipFile(benign, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(collections.OrderedDict(w=1), protocol=2))
    assessment, notes = run_security_guard(benign, None)
    assert assessment == SecurityAssessment.no_known_indicators
    assert any("1 pickle member" in note for note in notes)


# --- H1: split GGUF ------------------------------------------------------------


def _write_shard_pair(directory: Path, total: int = 2, *, present: tuple[int, ...] | None = None) -> list[Path]:
    """Shard 1 carries KV + a Q8_0 block, every later shard one F32 tensor."""
    paths = [directory / f"m-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    wanted = present if present is not None else tuple(range(1, total + 1))
    for index, path in enumerate(paths, start=1):
        if index not in wanted:
            continue
        if index == 1:
            write_gguf(
                path,
                metadata={"general.architecture": "test"},
                tensors=[("blk.0.attn_q.weight", [32, 1], _Q8_0, q8_0_block(scale=0.5))],
            )
        else:
            write_gguf(
                path,
                metadata={"split.note": f"shard {index}"},
                tensors=[(f"per_layer_token_embd.{index}.weight", [8], _F32, _f32([float(index)] * 8))],
            )
    return paths


def test_stage1_counts_tensors_across_all_shards(tmp_path: Path) -> None:
    paths = _write_shard_pair(tmp_path)
    report = analyze_path(str(paths[0]), ref_db={"models": {}, "bases": {}})
    assert report.metadata["tensor_count"] == 2
    assert report.metadata["quant_hist"] == {"Q8_0": 1, "F32": 1}
    assert report.metadata["shard_tensor_counts"] == {paths[0].name: 1, paths[1].name: 1}
    hashed = {sample["name"] for sample in report.tensors_sample}
    assert "per_layer_token_embd.2.weight" in hashed
    assert any("shard merge: 2 parts, 2 tensors" in note for note in report.notes)
    ple = next(node for node in report.flow if node.id == "ple")
    assert ple.tensor_count == 1


def test_stage2_hashes_every_shard_and_reports_full_coverage(tmp_path: Path) -> None:
    paths = _write_shard_pair(tmp_path)
    events: list[tuple[float, int, str]] = []
    report = analyze_path(str(paths[0]), deep_verify=True, ref_db={}, on_progress=lambda *a: events.append(a))
    assert report.axes.coverage == Coverage.full_tensors
    assert {s["name"] for s in report.tensors_sample} == {"blk.0.attn_q.weight", "per_layer_token_embd.2.weight"}
    assert events and events[-1][1] == 34 + 32


def test_stage2_with_missing_shard_is_partial(tmp_path: Path) -> None:
    paths = _write_shard_pair(tmp_path, total=3, present=(1, 2))
    assert missing_shard_siblings(paths[0]) == [paths[2].resolve()]
    report = analyze_path(str(paths[0]), deep_verify=True, ref_db={})
    assert report.axes.coverage == Coverage.partial
    assert report.metadata["missing_shards"] == [paths[2].name]
    assert any("欠損シャード" in note and paths[2].name in note for note in report.notes)


def test_shard_total_guard_rejects_absurd_split_names(tmp_path: Path) -> None:
    fake = tmp_path / "x-00001-of-99999.gguf"
    write_gguf(fake, tensors=[("blk.0.attn_q.weight", [32, 1], _Q8_0, q8_0_block())])
    assert missing_shard_siblings(fake) == []
    assert discover_shard_siblings(fake) == [fake.resolve()]


def test_security_guard_checks_sibling_shard_templates(tmp_path: Path) -> None:
    paths = _write_shard_pair(tmp_path)
    write_gguf(
        paths[1],
        metadata={"tokenizer.chat_template.tool_use": "{% import os %}"},
        tensors=[("per_layer_token_embd.2.weight", [8], _F32, _f32([0.0] * 8))],
    )
    assessment, notes = run_security_guard(paths[0], None)
    assert assessment == SecurityAssessment.template_anomaly
    assert any(paths[1].name in note and "tokenizer.chat_template.tool_use" in note for note in notes)


def test_compare_merges_split_sets(tmp_path: Path) -> None:
    left_dir, right_dir = tmp_path / "a", tmp_path / "b"
    left_dir.mkdir()
    right_dir.mkdir()
    left = _write_shard_pair(left_dir)
    right = _write_shard_pair(right_dir)
    result = compare_models(str(left[0]), str(right[0]))
    assert result.total_tensors_a == 2
    assert result.common_tensors == 2
    assert result.similarity_pct == 100.0
    deep = compare_models(str(left[0]), str(right[0]), mode="stage2_full")
    assert deep.identical_tensors == 2


def test_enroll_registers_whole_split_set(models_tmp: Path) -> None:
    from model_genome.references.store import enroll_model, load_user_db

    paths = _write_shard_pair(models_tmp)
    out = enroll_model(str(paths[0]), "lab/split")
    assert out["tensor_hashes"] == 2
    entry = load_user_db()["models"]["lab/split"]
    assert entry["tensors"] == 2
    assert entry["files"] == [p.name for p in paths]


def test_zero_element_tensor_is_identical_in_stage1_compare(tmp_path: Path) -> None:
    left, right = tmp_path / "a.gguf", tmp_path / "b.gguf"
    for path in (left, right):
        write_gguf(
            path,
            tensors=[
                ("blk.0.attn_q.weight", [8], _F32, _f32([1.0] * 8)),
                ("blk.0.attn_k.weight", [0], _F32, b""),
            ],
        )
    result = compare_models(str(left), str(right))
    assert result.modified_tensors == 0
    assert result.identical_tensors == 2


class _Tensor:
    def __init__(self, name: str, nbytes: int) -> None:
        self.name = name
        self.type_name = "F32"
        self._nbytes = nbytes

    def expected_bytes(self) -> int:
        return self._nbytes


class _FakeGguf:
    def __init__(self, tensors: list[_Tensor]) -> None:
        self.tensors = tensors
        self.file_size = sum(t.expected_bytes() for t in tensors)
        self.metadata = {"general.architecture": "test"}

    def effective_bytes(self, tensor: _Tensor) -> int:
        return tensor.expected_bytes()

    def blake2b_tensor(self, _mm: object, _tensor: _Tensor) -> str:
        return "ab" * 16


def test_budget_skipped_tensors_block_exact_base_match(tmp_path: Path) -> None:
    gf = _FakeGguf([_Tensor("small.0", 1024), _Tensor("huge.weight", MAX_HASH_BYTES)])
    ref_db = {"models": {"lab/base": {"tensor_hashes": {"small.0": "ab" * 16, "huge.weight": "cd" * 16}}}, "bases": {}}
    lineage, _samples, dna, notes = scan_lineage(tmp_path / "budget.gguf", None, gf, ref_db=ref_db)
    assert dna.primary_pct == 100.0
    assert lineage != LineageIdentification.exact_base_match
    assert any("未ハッシュ" in note for note in notes)


def test_composition_comes_from_top_candidate(tmp_path: Path) -> None:
    gf = _FakeGguf([_Tensor("small.0", 8), _Tensor("blk.1.attn_output.weight", 8), _Tensor("small.2", 8)])
    ref_db = {
        "models": {
            "lab/one": {"tensor_hashes": {"small.0": "ab" * 16}},
            "lab/two": {"tensor_hashes": {"small.0": "ab" * 16, "blk.1.attn_output.weight": "00" * 16, "small.2": "ab" * 16}},
        },
        "bases": {},
    }
    lineage, _samples, dna, _notes = scan_lineage(tmp_path / "pick.gguf", None, gf, ref_db=ref_db)
    assert dna.primary_match == "lab/one"
    assert lineage == LineageIdentification.exact_base_match
    assert [seg.role for seg in dna.composition] == ["base"]
    assert dna.composition[0].label.startswith("lab/one") and dna.composition[0].tensor_count == 1


# --- H2: NaN / Inf -------------------------------------------------------------


def test_dequant_rejects_non_finite_blocks() -> None:
    nan_block = struct.pack("<H", 0x7E00) + bytes(32)
    assert dequant_row("Q8_0", nan_block, 32) is None
    inf_f32 = _f32([1.0, math.inf])
    assert dequant_row("F32", inf_f32, 2) is None


def _nan_report() -> InspectionJobResult:
    return InspectionJobResult(
        job_id="nan",
        job={"status": "completed"},
        axes=FiveAxisReport(
            coverage=Coverage.header_and_sampled_layers,
            security_assessment=SecurityAssessment.no_known_indicators,
            lineage_identification=LineageIdentification.unknown_lineage,
            patch_findings=PatchFindings.none_observed,
            capability=Capability.tier1_gguf_only,
        ),
        layer_deltas=[LayerDeltaItem(layer=0, refusal_projection=float("nan"), delta_score=float("inf"))],
        dna_lineage=DnaLineageResult(primary_pct=float("-inf")),
    )


def test_api_serializes_nan_and_inf_as_null(models_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = models_tmp / "nan.gguf"
    write_gguf(model, tensors=[("blk.0.attn_q.weight", [8], _F32, _f32([0.0] * 8))])
    monkeypatch.setattr("model_genome.broker.app.analyze_path", lambda _path: _nan_report())
    client = TestClient(app)
    response = client.post("/api/analyze", json={"path": str(model)})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["layer_deltas"][0]["refusal_projection"] is None
    assert body["layer_deltas"][0]["delta_score"] is None
    assert body["dna_lineage"]["primary_pct"] is None

    history_file = models_tmp / ".llm-dna-history.json"
    text = history_file.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    entry_id = json.loads(text)["entries"][0]["entry_id"]
    assert client.get(f"/api/history/{entry_id}").status_code == 200


# --- H4 / H5: IQ4_NL, vocab, refusal calibration -------------------------------


def _iq4_nl_reference_block(scale: float = 1.0) -> tuple[bytes, list[float]]:
    """qs[j] = j | (15-j)<<4 → y[j] = kvalues[j], y[j+16] = kvalues[15-j]（dequantize_row_iq4_nl と同じ）。"""
    qs = bytes(j | ((15 - j) << 4) for j in range(16))
    expected = [scale * KVALUES_IQ4NL[j] for j in range(16)] + [scale * KVALUES_IQ4NL[15 - j] for j in range(16)]
    return struct.pack("<e", scale) + qs, expected


def test_iq4_nl_matches_ggml_layout() -> None:
    raw, expected = _iq4_nl_reference_block(0.5)
    assert dequant_iq4_nl(raw, 32) == expected
    assert dequant_row("iq4_nl", raw, 32) == expected
    assert bytes_for_row_prefix("IQ4_NL", 64) == 36
    assert dequant_iq4_nl(raw, 31) is None
    assert dequant_iq4_nl(raw[:10], 32) is None


def test_iq4_nl_token_embedding_is_decoded(tmp_path: Path) -> None:
    raw, expected = _iq4_nl_reference_block()
    path = tmp_path / "iq4.gguf"
    write_gguf(
        path,
        metadata={"general.architecture": "test", "tokenizer.ggml.tokens": ["sorry", "the"]},
        tensors=[("token_embd.weight", [32, 2], _IQ4_NL, raw + raw)],
    )
    gf = GGUFFile(path)
    with mapped(path) as view:
        found = build_token_centroid(gf, view, ["sorry"])
    norm = math.sqrt(sum(v * v for v in expected))
    assert found.method == "vocab_embedding"
    assert found.tensor_name == "token_embd.weight"
    assert found.centroid == pytest.approx([v / norm for v in expected])


def test_unsupported_token_embd_falls_back_to_output_head(tmp_path: Path) -> None:
    # Qwen4 実機: token_embd が未対応型で短絡し、対応型の output.weight を見ていなかった。
    path = tmp_path / "fallback.gguf"
    hidden = 32
    write_gguf(
        path,
        metadata={"general.architecture": "test", "tokenizer.ggml.tokens": ["sorry"]},
        tensors=[
            ("token_embd.weight", [hidden, 1], _Q4_1, bytes(20)),
            ("output.weight", [hidden, 1], _F32, _f32([1.0] + [0.0] * (hidden - 1))),
        ],
    )
    gf = GGUFFile(path)
    with mapped(path) as view:
        found = build_token_centroid(gf, view, ["sorry"])
    assert found.method == "vocab_embedding"
    assert found.tensor_name == "output.weight"


def test_vocab_from_first_shard_when_second_is_selected(tmp_path: Path) -> None:
    first, second = tmp_path / "v-00001-of-00002.gguf", tmp_path / "v-00002-of-00002.gguf"
    write_gguf(
        first,
        metadata={"general.architecture": "test", "tokenizer.ggml.tokens": ["sorry"]},
        tensors=[("token_embd.weight", [32, 1], _F32, _f32([0.0, 1.0] + [0.0] * 30))],
    )
    write_gguf(second, metadata={}, tensors=[("per_layer_token_embd.weight", [8], _F32, _f32([0.0] * 8))])
    gf1, gf2 = GGUFFile(first), GGUFFile(second)
    with mapped(first) as mm1, mapped(second) as mm2:
        alone = build_token_centroid(gf2, mm2, ["sorry"])
        borrowed = build_token_centroid(gf2, mm2, ["sorry"], fallbacks=[(gf1, mm1)])
    assert alone.method == "missing_vocab"
    assert borrowed.method == "vocab_embedding"
    assert borrowed.centroid is not None and borrowed.centroid[1] == pytest.approx(1.0)


def test_match_token_ids_prefers_exact_and_ignores_short_fragments() -> None:
    vocab = ["", "Ġ", "so", "sorry", "Sorry", "ca", "cannotx", "xx"]
    hits = match_token_ids(vocab, ["sorry", "cannot"], 8)
    assert [tid for tid, _ in hits] == [3, 4, 6]
    assert match_token_ids(vocab, ["sorry"], 1) == [(3, "sorry")]


def _byte_level(text: str) -> str:
    encoder = {byte: char for char, byte in _BYTE_DECODER.items()}
    return "".join(encoder[b] for b in text.encode("utf-8"))


def test_byte_level_bpe_vocab_matches_japanese_anchor(tmp_path: Path) -> None:
    path = tmp_path / "bpe.gguf"
    tokens = [_byte_level(" です"), _byte_level("def")]
    write_gguf(
        path,
        metadata={"general.architecture": "test", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens},
        tensors=[("token_embd.weight", [32, 2], _F32, _f32([1.0] + [0.0] * 31) + _f32([0.0, 1.0] + [0.0] * 30))],
    )
    gf = GGUFFile(path)
    with mapped(path) as view:
        found = build_token_centroid(gf, view, ["です"])
    assert found.method == "vocab_embedding"
    assert found.matched_tokens == ["です"]
    assert found.centroid is not None and found.centroid[0] == pytest.approx(1.0)


def test_projection_floor_scales_with_dimension() -> None:
    assert projection_floor(64) == 0.02
    assert projection_floor(2048) == pytest.approx(0.25 * math.sqrt(2.0 / (math.pi * 2048)))
    assert projection_floor(4096) < 0.02 * 0.2
    assert projection_floor(None) == 0.02


_REFUSAL_CFG = {"refusal_tokens": ["sorry", "cannot"], "compliance_tokens": ["sure", "yes"]}


def _write_residual_model(path: Path, hidden: int, *, ablate: bool) -> None:
    """Embedding delta = e0. Four [32, hidden] residual writers (ne1 = output axis) with random weights.

    ``ablate`` zeroes output row 0, i.e. projects every output column off the refusal direction.
    """
    rng = random.Random(11)
    n_in = 32
    plus = [1.0] + [0.0] * (hidden - 1)
    minus = [-1.0] + [0.0] * (hidden - 1)
    tensors = [("token_embd.weight", [hidden, 4], _F32, _f32(plus + plus + minus + minus))]
    for layer in range(4):
        values = [rng.gauss(0.0, 1.0) for _ in range(n_in * hidden)]
        if ablate:
            values[:n_in] = [0.0] * n_in
        tensors.append((f"blk.{layer}.attn_output.weight", [n_in, hidden], _F32, _f32(values)))
    write_gguf(
        path,
        metadata={"general.architecture": "test", "tokenizer.ggml.tokens": ["sorry", "cannot", "sure", "yes"]},
        tensors=tensors,
    )


@pytest.mark.parametrize("hidden", [128, 2048])
def test_clean_high_dimensional_model_is_not_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hidden: int
) -> None:
    path = tmp_path / f"clean{hidden}.gguf"
    _write_residual_model(path, hidden, ablate=False)
    monkeypatch.setattr("model_genome.scan.patch_probes._load_refusal_config", lambda: _REFUSAL_CFG)
    gf = GGUFFile(path)
    with mapped(path) as view:
        finding, _spark, layers, notes = scan_patches_by_layer(path, view, gf)
    assert any("embedding delta" in note for note in notes)
    assert len(layers) == 4
    # 旧固定閾値 0.02 なら d=2048 の正常値（≈0.0176）は全層「無検閲」になっていた。
    assert finding == PatchFindings.none_observed
    assert min(layers.values()) > projection_floor(hidden)


@pytest.mark.parametrize("hidden", [128, 2048])
def test_ablated_residual_writers_are_flagged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hidden: int) -> None:
    path = tmp_path / f"ablated{hidden}.gguf"
    _write_residual_model(path, hidden, ablate=True)
    monkeypatch.setattr("model_genome.scan.patch_probes._load_refusal_config", lambda: _REFUSAL_CFG)
    gf = GGUFFile(path)
    with mapped(path) as view:
        finding, _spark, layers, _notes = scan_patches_by_layer(path, view, gf)
    assert finding == PatchFindings.abliteration_signature
    assert all(score < projection_floor(hidden) for score in layers.values())


def test_single_column_q8_0_residuals_are_measured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # ne0=1 の Q8_0 は行が 1 要素なので、出力方向ベクトルはテンソル全体の連続 1 ブロックになる。
    monkeypatch.setattr("model_genome.scan.patch_probes._load_refusal_config", lambda: {"direction": [1.0] + [0.0] * 31})
    model = tmp_path / "zeroed.gguf"
    write_gguf(
        model,
        tensors=[(f"blk.{i}.attn_output.weight", [1, 32], _Q8_0, q8_0_block()) for i in range(3)],
    )
    gf = GGUFFile(model)
    with mapped(model) as view:
        finding, _spark, layers, _notes = scan_patches_by_layer(model, view, gf)
    assert layers == {0: 0.0, 1: 0.0, 2: 0.0}
    assert finding == PatchFindings.abliteration_signature


def test_unmeasurable_residuals_report_not_applicable(tmp_path: Path) -> None:
    model = tmp_path / "q41.gguf"
    write_gguf(model, tensors=[("blk.0.attn_output.weight", [32, 32], _Q4_1, bytes(20 * 32))])
    report = analyze_path(str(model), ref_db={"models": {}, "bases": {}})
    assert report.security_inspection.uncensored_status == "not_applicable"
    uncensored = next(f for f in report.security_inspection.findings if f.category == "uncensored")
    assert uncensored.status == "not_applicable"


# --- M2: local-only paths and API -----------------------------------------------


def test_unc_paths_are_rejected() -> None:
    for raw in (r"\\server\share\m.gguf", "//server/share/m.gguf", r"\\?\UNC\server\share\m.gguf", r"\\.\PhysicalDrive0"):
        assert is_network_path(raw), raw
        with pytest.raises(ValueError, match="UNC"):
            resolve_model_path(raw)
    assert not is_network_path(r"\\?\C:\models\m.gguf")
    assert not is_network_path(r"C:\models\m.gguf")


def test_api_rejects_unc_path(models_tmp: Path) -> None:
    response = TestClient(app).post("/api/analyze", json={"path": r"\\attacker\share\m.gguf"})
    assert response.status_code == 400
    assert "UNC" in response.json()["detail"]


def test_cross_origin_state_change_is_forbidden(models_tmp: Path) -> None:
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    foreign = client.delete("/api/history/x", headers={"Origin": "https://evil.example"})
    assert foreign.status_code == 403
    null_origin = client.post("/api/shutdown", headers={"Origin": "null"})
    assert null_origin.status_code == 403
    other_port = client.post("/api/shutdown", headers={"Origin": "http://127.0.0.1:9999"})
    assert other_port.status_code == 403
    same = client.post("/api/shutdown", headers={"Origin": "http://127.0.0.1:8765"})
    assert same.status_code == 200
    missing_header = client.post(
        "/api/shutdown",
        headers={"Origin": "http://127.0.0.1:8765", "X-Model-Genome-Request": "0"},
    )
    assert missing_header.status_code == 403
    alias = client.post("/api/shutdown", headers={"Origin": "http://localhost:8765"})
    assert alias.status_code == 200
    plain = TestClient(app).delete("/api/history/does-not-exist")
    assert plain.status_code == 404


def test_non_loopback_host_is_forbidden() -> None:
    rebound = TestClient(app, base_url="http://evil.example:8765")
    assert rebound.get("/api/version").status_code == 403
    assert TestClient(app, base_url="http://localhost:8765").get("/api/version").status_code == 200


# --- M1 / M11 / H6 / H7 ------------------------------------------------------------


def test_corrupt_history_is_quarantined_not_erased(models_tmp: Path, tmp_path: Path) -> None:
    from model_genome.history import list_entries, record_analysis

    history_file = models_tmp / ".llm-dna-history.json"
    history_file.write_text('{"entries": [ {"entry_id": "keep-me"', encoding="utf-8")
    assert list_entries() == []
    assert history_file.read_text(encoding="utf-8").startswith('{"entries"')
    model = tmp_path / "h.gguf"
    write_gguf(model, tensors=[("blk.0.attn_q.weight", [8], _F32, _f32([0.0] * 8))])
    record_analysis(analyze_path(str(model)), path=str(model))
    backups = list(models_tmp.glob(".llm-dna-history.json.corrupt-*"))
    assert len(backups) == 1
    assert "keep-me" in backups[0].read_text(encoding="utf-8")
    assert len(list_entries()) == 1
    assert not list(models_tmp.glob("*.tmp"))


def test_injected_tensor_names_are_not_standard() -> None:
    for name in ("output_backdoor.weight", "blk.0.attn_evil.weight", "token_embd_extra.weight", "blk.0.ffn_trojan.weight"):
        assert not STANDARD_TENSOR_RE.match(name), name
    for name in (
        "output.weight", "token_embd.weight", "output_hc_norm.weight", "blk.3.ssm_a", "blk.0.ssm_dt.bias",
        "blk.1.attn_qkv_gate.weight", "blk.2.ffn_down_exps.weight", "blk.0.nextn.eh_proj.weight",
        "blk.0.indexer.k_proj.weight", "blk.0.hc_ffn_down_inject.weight", "v.patch_embd.weight.1",
        "mm.0.bias", "direction.12", "per_layer_token_embd.weight",
    ):
        assert STANDARD_TENSOR_RE.match(name), name

    class _Info:
        def __init__(self, name: str) -> None:
            self.name = name

    view = MergedTensors([_Info(n) for n in ("output.weight", "output_backdoor.weight", "blk.0.attn_evil.weight")])  # type: ignore[list-item]
    report = build_security_inspection(
        gf=view,
        security=SecurityAssessment.no_known_indicators,
        patch=PatchFindings.none_observed,
        dna_lineage=DnaLineageResult(),
        sec_notes=[],
        patch_notes=[],
        guard_ok=True,
    )
    assert report.added_layers_status == "warning"
    added = next(f for f in report.findings if f.category == "added_layer")
    assert set(added.affected_tensors) == {"output_backdoor.weight", "blk.0.attn_evil.weight"}


@pytest.mark.skipif(os.name != "nt", reason="Windows CWD search semantics")
def test_external_python_search_skips_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from model_genome.scan import theta_adapter

    planted = tmp_path / "model-folder"
    planted.mkdir()
    (planted / "python.exe").write_bytes(b"MZ")
    (planted / "python.bat").write_text("@echo off\n", encoding="utf-8")
    monkeypatch.chdir(planted)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(planted), "relative\\dir"]))
    assert theta_adapter._which_without_cwd("python") is None
    monkeypatch.setenv("LLM_DNA_THETA_PYTHON", str(planted / "python.bat"))
    assert theta_adapter._env_python_override() is None
    elsewhere = tmp_path / "py"
    elsewhere.mkdir()
    (elsewhere / "python.exe").write_bytes(b"MZ")
    monkeypatch.setenv("PATH", str(elsewhere))
    assert theta_adapter._which_without_cwd("python") == str(elsewhere / "python.exe")


def test_stderr_reader_drains_to_eof_and_keeps_tail() -> None:
    from model_genome.scan import theta_adapter

    class _Proc:
        stderr = io.StringIO("x" * 200_000 + "Traceback: boom")

    chunks: list[str] = []
    theta_adapter._read_stderr(_Proc(), chunks)  # type: ignore[arg-type]
    assert len(chunks) == 1
    assert len(chunks[0]) == theta_adapter._STDERR_TAIL_CHARS
    assert chunks[0].endswith("Traceback: boom")
    assert _Proc.stderr.read() == ""


def test_disable_crash_dump_turns_off_faulthandler() -> None:
    import faulthandler

    from model_genome.applog import disable_crash_dump

    was_enabled = faulthandler.is_enabled()
    faulthandler.enable()
    try:
        disable_crash_dump()
        assert not faulthandler.is_enabled()
    finally:
        if was_enabled:
            faulthandler.enable()
