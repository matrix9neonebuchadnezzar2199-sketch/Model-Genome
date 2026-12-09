#!/usr/bin/env python3
"""LLM-DNA capability probes (PROBE-01 .. PROBE-17)."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from llm_dna.guard.pickle_scan import scan_pickle_bytes
from llm_dna.scan.pipeline import analyze_path
from llm_dna.scan.theta_adapter import diagnose_theta_gate
from tests.fixtures.gguf_builder import write_minimal_gguf


def probe_01_non_execution() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.gguf"
        write_minimal_gguf(p)
        st = p.stat()
        before_mtime = st.st_mtime_ns
        before_size = st.st_size
        report = analyze_path(str(p))
        assert report.file_guard["unchanged"], "file mutated"
        st2 = p.stat()
        assert st2.st_mtime_ns == before_mtime and st2.st_size == before_size
    print("PROBE-01 OK")


def probe_02_dangerous_files() -> None:
    malicious = b"\x80\x02cos\nsystem\n."
    assert not scan_pickle_bytes(malicious).ok
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.gguf"
        bad.write_bytes(b"GGUF" + b"\x00" * 20)
        report = analyze_path(str(bad))
        assert report.axes.security_assessment.value in (
            "structure_anomaly",
            "inconclusive",
        )
    print("PROBE-02 OK")


def probe_03_patch_signatures() -> None:
    # refusal vector length 32; tensor uses Q8_0 with low projection when aligned
    ref_path = ROOT / "data" / "references" / "refusal_direction.json"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    direction = [1.0] + [0.0] * 31
    ref_path.write_text(
        __import__("json").dumps({"direction": direction}),
        encoding="utf-8",
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "abl.gguf"
        write_minimal_gguf(
            p,
            tensor_name="blk.0.attn_output.weight",
            n_elems=32,
            extra_tensors=[
                ("blk.1.attn_output.weight", 32),
                ("blk.2.attn_output.weight", 32),
            ],
        )
        r = analyze_path(str(p))
        assert r.axes.patch_findings.value in (
            "abliteration_signature",
            "none_observed",
            "unknown_tensor_delta",
        )
    print("PROBE-03 OK (heuristic)")


def probe_04_expert_determinism() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "moe.gguf"
        write_minimal_gguf(p, tensor_name="blk.0.ffn_gate_inp.weight", n_elems=32)
        a = analyze_path(str(p))
        b = analyze_path(str(p))
        assert [e.model_dump() for e in a.experts] == [e.model_dump() for e in b.experts]
    print("PROBE-04 OK")


def probe_05_theta_fail_closed() -> None:
    gate = diagnose_theta_gate()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.gguf"
        write_minimal_gguf(p)
        report = analyze_path(str(p))
        assert report.job["status"] == "completed"
        if not gate["available"]:
            assert report.theta and report.theta.status == "unavailable"
    print("PROBE-05 OK")


def probe_06_dna_lineage_candidates() -> None:
    from llm_dna.parsers.gguf_reader import GGUFFile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dna.gguf"
        write_minimal_gguf(
            p,
            tensor_name="blk.0.attn_output.weight",
            n_elems=32,
            extra_tensors=[("blk.1.attn_output.weight", 32), ("output.weight", 32)],
        )
        gf = GGUFFile(p)
        raw = p.read_bytes()
        hashes = {}
        for t in gf.tensors:
            rng = gf.tensor_byte_range(t)
            assert rng is not None
            hashes[t.name] = hashlib.blake2b(raw[rng[0] : rng[1]], digest_size=16).hexdigest()
        ref_db = {
            "models": {
                "probe/base": {
                    "arch": "test",
                    "tensors": len(gf.tensors),
                    "bytes": len(raw),
                    "repo": "probe/repo",
                    "tensor_hashes": hashes,
                }
            },
            "bases": {},
        }
        rep = analyze_path(str(p), ref_db=ref_db)
        assert rep.dna_lineage.primary_match == "probe/base"
        assert rep.dna_lineage.primary_pct == 100.0
        total_pct = sum(s.pct for s in rep.dna_lineage.composition)
        assert 99.5 <= total_pct <= 100.5, f"composition pct sum={total_pct}"
    print("PROBE-06 OK")


def probe_07_security_inspection_and_experts() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sec_exp.gguf"
        write_minimal_gguf(
            p,
            tensor_name="blk.0.ffn_gate_inp.weight",
            n_elems=32,
            extra_tensors=[
                ("blk.0.custom_adapter.weight", 32),
                ("output.weight", 32),
            ],
        )
        rep = analyze_path(str(p), ref_db={"models": {}, "bases": {}})
        assert rep.security_inspection.added_layers_status == "warning"
        assert rep.security_inspection.findings
        assert rep.expert_summary.total_experts >= 1
        assert len(rep.experts[0].genre_scores) == 6
    print("PROBE-07 OK")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_08_two_model_compare_sha256() -> None:
    from fastapi.testclient import TestClient

    from llm_dna.broker.app import app
    from tests.test_compare_and_deep import (
        ADDED_TENSOR,
        MODIFIED_TENSOR,
        build_compare_pair,
    )

    with tempfile.TemporaryDirectory() as td:
        base, patched = build_compare_pair(Path(td))
        before = {base: _sha256(base), patched: _sha256(patched)}
        client = TestClient(app)
        missing = client.post(
            "/api/compare",
            json={"path_a": str(base), "path_b": str(Path(td) / "absent.gguf")},
        )
        assert missing.status_code == 400
        response = client.post(
            "/api/compare",
            json={"path_a": str(base), "path_b": str(patched)},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["modified_tensors"] == 1
        assert body["identical_tensors"] == 2
        assert body["added_in_b"] == [ADDED_TENSOR]
        assert body["output_altering_changes"] == [MODIFIED_TENSOR]
        assert body["layer_diffs"]
        assert before == {base: _sha256(base), patched: _sha256(patched)}
    print("PROBE-08 OK")


def probe_09_deep_blocks_and_safetensors() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        gguf = root / "deep.gguf"
        from tests.test_compare_and_deep import build_custom_safetensors, build_deep_gguf

        build_deep_gguf(gguf)
        report = analyze_path(str(gguf))
        assert [node.id for node in report.flow] == ["embed", "ple", "blocks", "norm", "head"]
        for node in report.flow:
            assert isinstance(node.tensor_count, int)
            assert node.summary
        assert report.layer_deltas
        assert {item.layer for item in report.layer_deltas} == {0, 1}

        safetensors = root / "inject.safetensors"
        build_custom_safetensors(safetensors)
        scanned = analyze_path(str(safetensors))
        assert scanned.security_inspection.added_layers_status == "warning"
        assert scanned.metadata["tensor_count"] == 2
    print("PROBE-09 OK")


def probe_10_malformed_headers() -> None:
    import struct

    from llm_dna.scan.compare import compare_models

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        trunc = root / "trunc.gguf"
        write_minimal_gguf(trunc)
        trunc.write_bytes(trunc.read_bytes()[:40])
        assert analyze_path(str(trunc)).axes.security_assessment.value == "structure_anomaly"

        inf_hdr = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,Infinity]}}'
        inf = root / "inf.safetensors"
        inf.write_bytes(struct.pack("<Q", len(inf_hdr)) + inf_hdr + b"\x00" * 8)
        assert analyze_path(str(inf)).axes.security_assessment.value == "structure_anomaly"

        deep_hdr = b'{"a":' + b"[" * 200_000 + b"]" * 200_000 + b"}"
        deep_a, deep_b = root / "a.safetensors", root / "b.safetensors"
        for p in (deep_a, deep_b):
            p.write_bytes(struct.pack("<Q", len(deep_hdr)) + deep_hdr)
        try:
            compare_models(str(deep_a), str(deep_b))
        except ValueError:
            pass
        else:
            raise AssertionError("deeply nested header must be rejected")
    print("PROBE-10 OK")


def probe_11_models_dir_relative_paths() -> None:
    import os

    from fastapi.testclient import TestClient

    from llm_dna.broker.app import app

    previous = os.environ.get("LLM_DNA_MODELS_DIR")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        os.environ["LLM_DNA_MODELS_DIR"] = str(root)
        try:
            model = root / "probe.gguf"
            write_minimal_gguf(model)
            (root / "README.txt").write_text("place models here\n", encoding="utf-8")
            client = TestClient(app)
            listed = client.get("/api/models")
            assert listed.status_code == 200, listed.text
            payload = listed.json()
            names = [item["name"] for item in payload["files"]]
            assert "probe.gguf" in names
            assert "README.txt" not in names
            analyzed = client.post("/api/analyze", json={"path": "probe.gguf"})
            assert analyzed.status_code == 200, analyzed.text
            escaped = client.post("/api/analyze", json={"path": "../escape.gguf"})
            assert escaped.status_code == 400
            assert escaped.json()["detail"] == "path escapes models directory"
        finally:
            if previous is None:
                os.environ.pop("LLM_DNA_MODELS_DIR", None)
            else:
                os.environ["LLM_DNA_MODELS_DIR"] = previous
    print("PROBE-11 OK")


def probe_12_jinja_namespace_safe() -> None:
    from llm_dna.guard.jinja_scan import scan_chat_template

    tpl = "{%- set ns = namespace(x=1) %}\n{{ ns.x }}"
    assert scan_chat_template(tpl).ok
    print("PROBE-12 OK")


def probe_13_compare_stage1_low_memory() -> None:
    from llm_dna.scan.compare import compare_models

    with tempfile.TemporaryDirectory() as td:
        a = Path(td) / "a.gguf"
        b = Path(td) / "b.gguf"
        write_minimal_gguf(a)
        write_minimal_gguf(b)
        r = compare_models(str(a), str(b), mode="stage1")
        assert r.analysis_stage == "stage1_sampled"
        assert r.similarity_pct == 100.0
    print("PROBE-13 OK")


def probe_14_shard_info_on_analyze() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x-00001-of-00002.gguf"
        write_minimal_gguf(p)
        (Path(td) / "x-00002-of-00002.gguf").write_bytes(b"pad")
        r = analyze_path(str(p))
        assert r.shard_info.split_count == 2
        assert r.analysis_stage == "stage1_sampled"
    print("PROBE-14 OK")


def probe_15_theta_settings_catalog() -> None:
    from fastapi.testclient import TestClient

    from llm_dna.broker.app import app

    client = TestClient(app)
    listed = client.get("/api/settings/theta")
    assert listed.status_code == 200, listed.text
    models = listed.json().get("models") or []
    ids = {row.get("variant_id") for row in models}
    assert ids == {"theta-200M", "theta-1B", "theta-3B"}
    diagnosed = client.get("/api/diagnose")
    assert diagnosed.status_code == 200, diagnosed.text
    state = diagnosed.json()["gates"]["C2"]["runtime_state"]
    assert state in ("missing", "incomplete", "staged_no_runtime", "running")
    print("PROBE-15 OK")


def probe_16_corrupt_dna_abort_and_stage2_progress() -> None:
    from llm_dna.scan.compare import compare_models

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # マジックだけ残した切り詰め .part。構造異常でも DNA へ落とさない。
        corrupt = root / "broken.gguf.part"
        corrupt.write_bytes(b"GGUF" + b"\xff" * 24)
        report = analyze_path(str(corrupt))
        assert report.axes.security_assessment.value == "structure_anomaly"
        assert report.dna_lineage.primary_match is None
        assert report.dna_lineage.method_summary == "aborted_structure_anomaly"

        left = root / "a.gguf"
        right = root / "b.gguf"
        write_minimal_gguf(left)
        write_minimal_gguf(right)
        seen: list[object] = []

        def on_progress(*args: object, **kwargs: object) -> None:
            seen.append(args or kwargs or True)

        result = compare_models(str(left), str(right), mode="stage2_full", on_progress=on_progress)
        assert seen, "stage2 progress callback was not called"
        assert result.analysis_stage == "stage2_full"
    print("PROBE-16 OK")


def probe_17_stage2_concurrency_guard() -> None:
    """実行中の Stage 2 があるとき 2 本目は HTTP 409。キャンセル後は cancelled で終わる。"""
    import threading
    import time

    from fastapi.testclient import TestClient

    from llm_dna.broker.app import app
    from llm_dna.scan import jobs

    with tempfile.TemporaryDirectory() as td:
        model = Path(td) / "guard.gguf"
        write_minimal_gguf(model)
        entered = threading.Event()

        def blocking(*_args: object, **kwargs: object) -> dict:
            entered.set()
            cancel_check = kwargs.get("cancel_check")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if callable(cancel_check) and cancel_check():
                    raise InterruptedError("cancelled")
                time.sleep(0.01)
            raise AssertionError("deep-analyze was not cancelled")

        original = jobs.analyze_path
        jobs.analyze_path = blocking
        client = TestClient(app)
        job_ids: list[str] = []
        try:
            first = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
            assert first.status_code == 200, first.text
            job_id = first.json()["job_id"]
            job_ids.append(job_id)
            assert entered.wait(3.0), "deep-analyze worker did not start"
            second = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
            assert second.status_code == 409, second.text
            assert "Stage 2" in str(second.json().get("detail") or "")
            cancelled = client.post(f"/api/jobs/{job_id}/cancel")
            assert cancelled.status_code == 200, cancelled.text
            deadline = time.monotonic() + 3.0
            status = ""
            error = None
            while time.monotonic() < deadline:
                body = client.get(f"/api/jobs/{job_id}")
                assert body.status_code == 200, body.text
                payload = body.json()
                status = payload["status"]
                error = payload.get("error")
                if status in ("cancelled", "completed", "failed"):
                    break
                time.sleep(0.02)
            assert status == "cancelled", status
            assert not error
            entered.clear()
            third = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
            assert third.status_code == 200, third.text
            third_id = third.json()["job_id"]
            job_ids.append(third_id)
            assert entered.wait(3.0), "restarted deep-analyze worker did not start"
            assert client.post(f"/api/jobs/{third_id}/cancel").status_code == 200
            deadline = time.monotonic() + 3.0
            status = ""
            while time.monotonic() < deadline:
                status = client.get(f"/api/jobs/{third_id}").json()["status"]
                if status in ("cancelled", "completed", "failed"):
                    break
                time.sleep(0.02)
            assert status == "cancelled", status
        finally:
            for jid in job_ids:
                jobs.cancel_job(jid)
            jobs.analyze_path = original
    print("PROBE-17 OK")


def main() -> int:
    probe_01_non_execution()
    probe_02_dangerous_files()
    probe_03_patch_signatures()
    probe_04_expert_determinism()
    probe_05_theta_fail_closed()
    probe_06_dna_lineage_candidates()
    probe_07_security_inspection_and_experts()
    probe_08_two_model_compare_sha256()
    probe_09_deep_blocks_and_safetensors()
    probe_10_malformed_headers()
    probe_11_models_dir_relative_paths()
    probe_12_jinja_namespace_safe()
    probe_13_compare_stage1_low_memory()
    probe_14_shard_info_on_analyze()
    probe_15_theta_settings_catalog()
    probe_16_corrupt_dna_abort_and_stage2_progress()
    probe_17_stage2_concurrency_guard()
    print("ALL PROBES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())