"""Phase 14: inspection_scope honesty (pickle/ZIP, shards, safetensors header, guards)."""
from __future__ import annotations

import collections
import pickle
import zipfile
from pathlib import Path

import pytest

from model_genome.guard.pickle_scan import MAX_ZIP_ENTRIES, scan_pickle_bytes, scan_zip_pickles
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.security import build_pickle_zip_scope, run_security_guard
from model_genome.schema.report import SecurityAssessment
from tests.fixtures.gguf_builder import write_gguf
from tests.test_v115_bugfixes import _write_shard_pair


@pytest.fixture
def models_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(root))
    return root


def _scope_area(scope: list, area: str):
    return next(row for row in scope if row.area == area)


def test_malformed_pickle_scope_partial_and_guard_not_clean(tmp_path: Path, models_tmp: Path) -> None:
    bad = models_tmp / "broken.pt"
    bad.write_bytes(b"\x80\x03not_a_valid_pickle_stream")
    scope: list = []
    assessment, _ = run_security_guard(bad, None, scope=scope)
    pz = _scope_area(scope, "pickle_zip")
    assert pz.state in ("partial", "not_checked")
    assert assessment == SecurityAssessment.inconclusive
    report = analyze_path(str(bad))
    fg = next(f for f in report.security_inspection.findings if f.category == "file_guard")
    assert fg.status == "warning"
    assert fg.severity != "high"
    assert _scope_area(report.inspection_scope, "pickle_zip").state != "complete"


def test_benign_zip_pickle_scope_complete(tmp_path: Path) -> None:
    path = tmp_path / "ok.pt"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(collections.OrderedDict(w=1), protocol=2))
    zr = scan_zip_pickles(path)
    area = build_pickle_zip_scope(zr)
    assert area.state == "complete"
    assert area.unit == "zip_member"
    assessment, _ = run_security_guard(path, None, scope=[])
    assert assessment == SecurityAssessment.no_known_indicators


def test_bad_zip_container_not_checked(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    path.write_bytes(b"PK\x03\x04" + b"\xff" * 64)
    zr = scan_zip_pickles(path)
    area = build_pickle_zip_scope(zr)
    assert area.state == "not_checked"
    assert zr.zip_unreadable


def test_opcode_budget_marks_partial_without_malicious(tmp_path: Path) -> None:
    payload = pickle.dumps({"x": 1}, protocol=2)
    result = scan_pickle_bytes(payload, max_ops=2)
    area = build_pickle_zip_scope(result)
    assert area.state == "partial"
    assert result.opcode_budget_hit
    assert area.unit == "byte"


def test_zip_entry_cap_reason_in_scope(tmp_path: Path) -> None:
    path = tmp_path / "many.zip.pt"
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(MAX_ZIP_ENTRIES + 5):
            archive.writestr(f"e{index}.txt", b"x")
    zr = scan_zip_pickles(path)
    area = build_pickle_zip_scope(zr)
    assert area.state == "partial"
    assert area.unit == "zip_entry"
    assert zr.zip_entries_total == MAX_ZIP_ENTRIES + 5
    assert zr.zip_entry_cap_exceeded
    assert any("zip_entry_cap" in reason for reason in area.reasons)


def test_missing_gguf_shard_partial_scope(models_tmp: Path) -> None:
    paths = _write_shard_pair(models_tmp, total=2, present=(1,))
    report = analyze_path(str(paths[0]))
    shards = _scope_area(report.inspection_scope, "gguf_shards")
    assert shards.state == "partial"
    assert shards.total is not None and shards.total >= 2


def test_safetensors_header_vs_tensor_sample(models_tmp: Path) -> None:
    header = (
        b'{"tensor_a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, '
        b'"__metadata__": {"format": "pt"}}'
    )
    body = b"\x00" * 8
    blob = len(header).to_bytes(8, "little") + header + body
    path = models_tmp / "tiny.safetensors"
    path.write_bytes(blob)
    report = analyze_path(str(path))
    hdr = _scope_area(report.inspection_scope, "safetensors_header")
    sample = _scope_area(report.inspection_scope, "tensor_sample")
    assert hdr.state == "complete"
    assert sample.state == "partial"
    assert sample.unit == "header_preview"
    assert sample.checked < sample.total or sample.total == 1


def test_inspection_scope_unique_areas(models_tmp: Path) -> None:
    path = models_tmp / "mini.gguf"
    write_gguf(path, metadata={"general.architecture": "test"}, tensors=[])
    report = analyze_path(str(path))
    areas = [row.area for row in report.inspection_scope]
    assert len(areas) == len(set(areas))
    assert len(areas) >= 1


def test_benign_then_malformed_second_segment_at_eof(tmp_path: Path) -> None:
    benign = pickle.dumps(collections.OrderedDict(a=1), protocol=2)
    tail = b"\x80\x03corrupt_pickle_eof"
    result = scan_pickle_bytes(benign + tail)
    assert result.pickles == 1
    assert result.segment_parse_interrupted
    area = build_pickle_zip_scope(result)
    assert area.state == "partial"
    assert not result.ok or result.parse_error
    scope: list = []
    path = tmp_path / "concat.pt"
    path.write_bytes(benign + tail)
    assessment, _ = run_security_guard(path, None, scope=scope)
    assert assessment == SecurityAssessment.inconclusive


def test_zip_malformed_pkl_member_inconclusive(tmp_path: Path) -> None:
    path = tmp_path / "bad_member.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", b"\x80\x03not_valid_pickle")
    zr = scan_zip_pickles(path)
    area = build_pickle_zip_scope(zr)
    assert area.state == "partial"
    assert zr.member_parse_errors == 1
    assessment, _ = run_security_guard(path, None, scope=[])
    assert assessment == SecurityAssessment.inconclusive


def test_malicious_pickle_still_detected_with_scope(tmp_path: Path) -> None:
    evil = tmp_path / "evil.pkl"
    evil.write_bytes(b"cos\nsystem\n(S'x'\ntR.")
    scope: list = []
    assessment, _ = run_security_guard(evil, None, scope=scope)
    assert assessment == SecurityAssessment.malicious_opcode_detected
    assert _scope_area(scope, "pickle_zip").state != "not_checked"


def test_zip_opcode_budget_benign_inconclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = pickle.dumps(collections.OrderedDict((str(i), i) for i in range(400)), protocol=2)
    path = tmp_path / "budget.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", payload)
        archive.writestr("archive/data/0", b"\x00" * (2 * 1024 * 1024))
    real_scan = scan_zip_pickles

    def _limited(target: Path, **kwargs: object):
        kwargs["max_ops"] = 12
        return real_scan(target, **kwargs)

    monkeypatch.setattr("model_genome.scan.security.scan_zip_pickles", _limited)
    zr = real_scan(path, max_ops=12)
    assert not zr.signal_hits
    assert zr.member_opcode_budget_hits >= 1
    assessment, _ = run_security_guard(path, None, scope=[])
    assert assessment == SecurityAssessment.inconclusive


def test_gguf_tensor_sample_fingerprint_not_whole(models_tmp: Path) -> None:
    path = models_tmp / "fp.gguf"
    write_gguf(path, metadata={"general.architecture": "test"}, tensors=[])
    report = analyze_path(str(path))
    sample = _scope_area(report.inspection_scope, "tensor_sample")
    assert sample.unit == "tensor_fingerprint"
    assert sample.state == "partial"


def test_analyze_benign_prefix_capped_pickle_neutral_guard(models_tmp: Path) -> None:
    prefix = pickle.dumps(collections.OrderedDict(ok=1), protocol=2)
    path = models_tmp / "capped.pt"
    path.write_bytes(prefix + b"\x00" * (5 * 1024 * 1024))
    report = analyze_path(str(path))
    assert report.axes.security_assessment == SecurityAssessment.inconclusive
    fg = next(f for f in report.security_inspection.findings if f.category == "file_guard")
    assert fg.status == "warning"
    assert fg.severity == "info"
    assert "inconclusive" in fg.evidence.lower() or "走査未完了" in fg.evidence
    pz = _scope_area(report.inspection_scope, "pickle_zip")
    assert pz.state == "partial"
    sf = _scope_area(report.inspection_scope, "security_five")
    assert sf.state == "partial"
    assert sf.checked <= sf.total


def test_file_format_scope_large_file_header_probe_only(tmp_path: Path) -> None:
    path = tmp_path / "large.gguf"
    path.write_bytes(b"GGUF" + b"\x00" * 8000)
    scope: list = []
    run_security_guard(path, None, scope=scope)
    ff = _scope_area(scope, "file_format")
    assert ff.state == "complete"
    assert ff.checked == ff.total == 256
    assert any("header_probe_limited_256" in reason for reason in ff.reasons)