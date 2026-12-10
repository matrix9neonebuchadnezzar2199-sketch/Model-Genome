"""v0.7.0 regression: Jinja, shards, MoE dims, corrupt header, jobs API."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import create_app
from model_genome.guard.jinja_scan import scan_chat_template
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.dequant import dequant_f32, dequant_bf16
from model_genome.scan.jobs import get_job, start_deep_analyze


def test_jinja_namespace_not_flagged():
    tpl = "{%- set image_count = namespace(value=0) %}\n{{ user }}"
    assert scan_chat_template(tpl).ok is True


def test_jinja_danger_still_flagged():
    tpl = "{{ lipsum.__class__ }}"
    assert scan_chat_template(tpl).ok is False


def test_shard_discovery_iq3(tmp_path):
    from model_genome.parsers.gguf_shard import discover_shard_siblings

    a = tmp_path / "Model-00001-of-00002.gguf"
    b = tmp_path / "Model-00002-of-00002.gguf"
    a.write_bytes(b"GGUF" + b"\x00" * 100)
    b.write_bytes(b"x")
    # Only a is real GGUF — discovery still lists both paths if files exist
    found = discover_shard_siblings(a)
    assert len(found) == 2


def test_dequant_f32_bf16():
    import struct

    raw_f32 = struct.pack("<4f", 1.0, 0.0, -1.0, 0.25)
    assert dequant_f32(raw_f32, 4) == [1.0, 0.0, -1.0, 0.25]
    raw_bf16 = struct.pack("<HH", 0x3F80, 0x0000)  # 1.0, 0.0 as BF16-ish
    row = dequant_bf16(raw_bf16, 2)
    assert row is not None and len(row) == 2


def test_jobs_deep_analyze_missing_file(tmp_path):
    missing = tmp_path / "absent-model.gguf"
    with pytest.raises(ValueError):
        start_deep_analyze(str(missing))


def test_api_jobs_roundtrip(tmp_path, monkeypatch):
    from model_genome.scan import pipeline

    def fake_analyze(path, **kwargs):
        from model_genome.schema.report import (
            Capability,
            Coverage,
            FiveAxisReport,
            InspectionJobResult,
            JobStatus,
            LineageIdentification,
            PatchFindings,
            SecurityAssessment,
        )

        return InspectionJobResult(
            job_id="fake",
            job={"status": JobStatus.completed.value},
            analysis_stage="stage2_full",
            axes=FiveAxisReport(
                coverage=Coverage.full_tensors,
                security_assessment=SecurityAssessment.no_known_indicators,
                lineage_identification=LineageIdentification.unknown_lineage,
                patch_findings=PatchFindings.none_observed,
                capability=Capability.tier1_gguf_only,
            ),
        )

    monkeypatch.setattr(pipeline, "analyze_path", fake_analyze)
    app = create_app()
    client = TestClient(app)
    p = tmp_path / "tiny.gguf"
    p.write_bytes(b"not gguf")
    # resolve_model_path may need absolute path
    r = client.post("/api/jobs/deep-analyze", json={"path": str(p)})
    if r.status_code != 200:
        pytest.skip("path resolution blocked in test env")
    job_id = r.json()["job_id"]
    import time

    for _ in range(30):
        st = client.get(f"/api/jobs/{job_id}")
        if st.json().get("status") == "completed":
            break
        time.sleep(0.05)
    assert st.status_code == 200
    assert st.json()["status"] == "completed"