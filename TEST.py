#!/usr/bin/env python3
"""Model-Genome capability probes (PROBE-01 .. PROBE-28)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from model_genome.guard.pickle_scan import scan_pickle_bytes
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.theta_adapter import diagnose_theta_gate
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
    # 同梱辞書（refusal_tokens / compliance_tokens 付き）を上書きしたまま残さない。
    original = ref_path.read_bytes() if ref_path.is_file() else None
    ref_path.write_text(
        __import__("json").dumps({"direction": direction}),
        encoding="utf-8",
    )
    try:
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
            ), r.axes.patch_findings.value
    finally:
        if original is None:
            ref_path.unlink(missing_ok=True)
        else:
            ref_path.write_bytes(original)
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
    from model_genome.parsers.gguf_reader import GGUFFile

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

    from model_genome.broker.app import app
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

    from model_genome.scan.compare import compare_models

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

    from model_genome.broker.app import app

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
    from model_genome.guard.jinja_scan import scan_chat_template

    tpl = "{%- set ns = namespace(x=1) %}\n{{ ns.x }}"
    assert scan_chat_template(tpl).ok
    print("PROBE-12 OK")


def probe_13_compare_stage1_low_memory() -> None:
    from model_genome.scan.compare import compare_models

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

    from model_genome.broker.app import app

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
    from model_genome.scan.compare import compare_models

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

    from model_genome.broker.app import app
    from model_genome.scan import jobs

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


def _push_models_dir(path: Path) -> str | None:
    import os

    previous = os.environ.get("LLM_DNA_MODELS_DIR")
    os.environ["LLM_DNA_MODELS_DIR"] = str(path)
    return previous


def _pop_models_dir(previous: str | None) -> None:
    import os

    if previous is None:
        os.environ.pop("LLM_DNA_MODELS_DIR", None)
    else:
        os.environ["LLM_DNA_MODELS_DIR"] = previous


def probe_18_q4k_q6k_and_vocab_moe() -> None:
    from model_genome.parsers.gguf_reader import GGUFFile
    from model_genome.scan.dequant import dequant_q4_0, dequant_q4_k, dequant_q6_k
    from model_genome.scan.expert_genre import map_experts
    from tests.test_v09_dequant_vocab_probes import (
        mapped,
        q4_0_reference_block,
        q4_k_reference_block,
        q6_k_reference_block,
        write_vocab_moe_gguf,
    )

    raw0, expected0 = q4_0_reference_block()
    assert dequant_q4_0(raw0, 32) == expected0
    raw4, expected4 = q4_k_reference_block()
    assert dequant_q4_k(raw4, 256) == expected4
    raw6, expected6 = q6_k_reference_block()
    assert dequant_q6_k(raw6, 256) == expected6
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "moe.gguf"
        write_vocab_moe_gguf(path)
        gf = GGUFFile(path)
        with mapped(path) as view:
            cells, summary = map_experts(gf, view)
        assert summary.affinity_method == "vocab_embedding"
        assert cells and cells[0].genre == "コード・構文"
        assert len(cells[0].genre_scores) == 6
    print("PROBE-18 OK")


def probe_19_arbitrary_hidden_refusal() -> None:
    from model_genome.parsers.gguf_reader import GGUFFile
    from model_genome.scan import patch_probes
    from tests.test_v09_dequant_vocab_probes import mapped, write_refusal_gguf

    cfg = {
        "refusal_tokens": ["sorry", "cannot"],
        "compliance_tokens": ["yes", "sure"],
    }
    original = patch_probes._load_refusal_config
    patch_probes._load_refusal_config = lambda: cfg
    try:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "refusal.gguf"
            write_refusal_gguf(path)
            gf = GGUFFile(path)
            with mapped(path) as view:
                _finding, spark, layers, notes = patch_probes.scan_patches_by_layer(path, view, gf)
            assert any("embedding delta" in note for note in notes), notes
            assert abs(layers[0] - 1.0) < 1e-6
            assert spark and abs(spark[0] - 1.0) < 1e-6
    finally:
        patch_probes._load_refusal_config = original
    print("PROBE-19 OK")


def probe_20_enroll_exact_dna_then_delete() -> None:
    from fastapi.testclient import TestClient

    from model_genome.broker.app import app

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        previous = _push_models_dir(root)
        try:
            model = root / "enroll.gguf"
            write_minimal_gguf(model)
            before = model.read_bytes()
            client = TestClient(app)
            enrolled = client.post(
                "/api/references/enroll",
                json={"path": str(model), "model_id": "lab/probe-20", "repo": "lab/repo"},
            )
            assert enrolled.status_code == 200, enrolled.text
            listed = client.get("/api/references")
            assert listed.status_code == 200
            assert any(row["model_id"] == "lab/probe-20" for row in listed.json()["user"])
            analyzed = client.post("/api/analyze", json={"path": str(model)})
            assert analyzed.status_code == 200, analyzed.text
            lineage = analyzed.json()["dna_lineage"]
            assert lineage["primary_match"] == "lab/probe-20"
            assert lineage["primary_pct"] == 100.0
            assert lineage["method_summary"] == "tensor_blake2b"
            assert model.read_bytes() == before
            rejected = client.post(
                "/api/references/enroll",
                json={"path": str(model), "model_id": "../escape"},
            )
            assert rejected.status_code == 400
            removed = client.delete("/api/references/lab/probe-20")
            assert removed.status_code == 200, removed.text
            after = client.get("/api/references")
            assert all(row["model_id"] != "lab/probe-20" for row in after.json()["user"])
        finally:
            _pop_models_dir(previous)
    print("PROBE-20 OK")


def probe_21_export_and_history() -> None:
    from model_genome.history import list_entries, record_analysis
    from model_genome.report_export import render_analysis_html
    from model_genome.scan.pipeline import analyze_path

    script = "<script>alert(1)</script>"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        previous = _push_models_dir(root)
        try:
            model = root / "hist.gguf"
            write_minimal_gguf(model)
            report = analyze_path(str(model))
            report.notes = [script]
            report.dna_lineage.primary_match = script
            page = render_analysis_html(report)
            assert "<script>" not in page
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page

            from fastapi.testclient import TestClient

            from model_genome.broker.app import app

            exported = TestClient(app).post(
                "/api/export/html",
                json={"kind": "analyze", "payload": report.model_dump()},
            )
            assert exported.status_code == 200, exported.text
            assert "<script>" not in exported.json()["html"]

            ids = [record_analysis(report, path=f"m-{index}.gguf") for index in range(51)]
            entries = list_entries()
            assert len(entries) == 50
            assert entries[0]["entry_id"] == ids[-1]
            assert ids[0] not in {row["entry_id"] for row in entries}
            out_json = root / "out.json"
            out_html = root / "out.html"
            out_json.write_text(
                __import__("json").dumps(report.model_dump(), ensure_ascii=False),
                encoding="utf-8",
            )
            out_html.write_text(page, encoding="utf-8")
            assert out_json.is_file() and out_html.is_file()
        finally:
            _pop_models_dir(previous)
    print("PROBE-21 OK")


def _wait_job(job_id: str, wanted: set[str], timeout: float = 5.0) -> str:
    import time

    from model_genome.scan import jobs

    deadline = time.monotonic() + timeout
    status = ""
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        status = job.status if job else ""
        if status in wanted:
            break
        time.sleep(0.01)
    return status


def probe_22_stage2_streaming_chunk_progress_cancel() -> None:
    """Stage 2 は mmap 全走査をせず 4MiB 読み。進捗とキャンセルはチャンク単位。"""
    import mmap

    from model_genome.parsers import tensor_io
    from model_genome.parsers.gguf_reader import GGUFFile
    from model_genome.scan.dna_diff import scan_lineage
    from tests.fixtures.gguf_builder import write_gguf

    with tempfile.TemporaryDirectory() as td:
        model = Path(td) / "single.gguf"
        write_gguf(model, tensors=[("per_layer_token_embd.weight", [1024], 0, bytes(range(256)) * 16)])
        stage1 = analyze_path(str(model))
        original_mmap_hash = GGUFFile.blake2b_tensor
        original_chunk = tensor_io._READ_CHUNK

        def forbidden(*_args: object, **_kwargs: object) -> str:
            raise AssertionError("Stage 2 hashed through mmap")

        GGUFFile.blake2b_tensor = forbidden  # type: ignore[method-assign]
        tensor_io._READ_CHUNK = 64
        try:
            stage2 = analyze_path(str(model), deep_verify=True)
            assert stage2.tensors_sample[0]["blake2b"] == stage1.tensors_sample[0]["blake2b"]
            gf = GGUFFile(model)
            seen: list[int] = []
            with model.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                try:
                    scan_lineage(
                        model,
                        mm,
                        gf,
                        ref_db={},
                        deep_verify=True,
                        on_progress=lambda _pct, done, _label: seen.append(done),
                        cancel_check=lambda: len(seen) >= 3,
                    )
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("chunk-level cancel did not interrupt")
            assert seen == [64, 128, 192], seen
        finally:
            GGUFFile.blake2b_tensor = original_mmap_hash  # type: ignore[method-assign]
            tensor_io._READ_CHUNK = original_chunk
    print("PROBE-22 OK")


def probe_23_q2_0_geometry_and_overlap_warning() -> None:
    from model_genome.parsers.gguf_reader import GGML_TYPES, GGUFFile, TensorInfo
    from tests.fixtures.gguf_builder import q8_0_block, write_gguf

    assert GGML_TYPES[42] == "Q2_0"
    assert TensorInfo("q2", [640, 2560, 512], 42, "Q2_0", 0).expected_bytes() == 235_929_600
    block = q8_0_block()
    with tempfile.TemporaryDirectory() as td:
        model = Path(td) / "overlap.gguf"
        write_gguf(
            model,
            tensors=[
                ("blk.0.attn_q.weight", [32, 2], 8, block),
                ("blk.0.attn_k.weight", [32, 2], 8, block * 2),
            ],
        )
        assert GGUFFile(model).overlap_warnings()
        report = analyze_path(str(model))
        assert report.axes.security_assessment.value != "structure_anomaly"
        assert any("tensor overlap" in note for note in report.notes)
    print("PROBE-23 OK")


def probe_24_stage2_job_lifecycle_and_listing() -> None:
    """失敗は型名付き、キャンセル中は 409、完了は履歴と GET /api/jobs に残る。"""
    import threading

    from fastapi.testclient import TestClient

    from model_genome.broker.app import app
    from model_genome.history import get_entry, list_entries
    from model_genome.scan import jobs

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        previous = _push_models_dir(root)
        original = jobs.analyze_path
        release = threading.Event()
        try:
            model = root / "job.gguf"
            write_minimal_gguf(model)
            client = TestClient(app)

            def memory_error(*_args: object, **_kwargs: object) -> None:
                raise MemoryError()

            jobs.analyze_path = memory_error
            # 意図的な失敗のトレースバックで summary.md の probe 欄を埋めない。
            with contextlib.redirect_stderr(io.StringIO()):
                failed_id = client.post("/api/jobs/deep-analyze", json={"path": str(model)}).json()["job_id"]
                assert _wait_job(failed_id, {"failed"}) == "failed"
            assert client.get(f"/api/jobs/{failed_id}").json()["error"] == "MemoryError"

            entered = threading.Event()

            def slow_to_stop(*_args: object, **_kwargs: object) -> None:
                entered.set()
                release.wait(5.0)
                raise InterruptedError("cancelled")

            jobs.analyze_path = slow_to_stop
            slow_id = client.post("/api/jobs/deep-analyze", json={"path": str(model)}).json()["job_id"]
            assert entered.wait(3.0)
            assert client.post(f"/api/jobs/{slow_id}/cancel").status_code == 200
            assert client.get(f"/api/jobs/{slow_id}").json()["status"] == "cancelling"
            busy = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
            assert busy.status_code == 409, busy.text
            release.set()
            assert _wait_job(slow_id, {"cancelled"}) == "cancelled"

            jobs.analyze_path = original
            ok_id = client.post("/api/jobs/deep-analyze", json={"path": str(model)}).json()["job_id"]
            assert _wait_job(ok_id, {"completed", "failed"}) == "completed"
            listed = {row["job_id"]: row for row in client.get("/api/jobs").json()["jobs"]}
            assert [Path(p).resolve() for p in listed[ok_id]["target_paths"]] == [model.resolve()]
            assert "result" not in listed[ok_id]
            newest = get_entry(list_entries()[0]["entry_id"])
            assert newest is not None and newest["result"]["analysis_stage"] == "stage2_full"
        finally:
            release.set()
            jobs.analyze_path = original
            _pop_models_dir(previous)
    print("PROBE-24 OK")


def probe_25_persistent_log_and_crash_hooks() -> None:
    import faulthandler
    import threading

    from model_genome import applog

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        previous = _push_models_dir(root)
        was_enabled = faulthandler.is_enabled()
        try:
            log_file = applog.setup_logging()
            assert log_file == root / "model-genome.log"
            assert faulthandler.is_enabled()
            worker = threading.Thread(target=lambda: 1 / 0, name="probe-25-thread")
            with contextlib.redirect_stderr(io.StringIO()):
                worker.start()
                worker.join()
            applog.shutdown_logging()
            text = log_file.read_text(encoding="utf-8")
            assert "start Model-Genome" in text
            assert "uncaught exception in thread probe-25-thread" in text
            assert (root / "model-genome-crash.log").is_file()
        finally:
            applog.teardown_logging()
            if was_enabled:
                faulthandler.enable()
            _pop_models_dir(previous)
    print("PROBE-25 OK")


def probe_26_unknown_quant_type_inference() -> None:
    """未登録の型 ID でも Stage 1/2・比較が完走し、切り詰めと密度矛盾だけは structure_anomaly になる。"""
    from model_genome.parsers.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, GGUFFile
    from model_genome.scan.compare import compare_models
    from tests.fixtures.gguf_builder import q8_0_block, write_gguf

    official = {34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3"}
    assert all(GGML_TYPES[type_id] == name for type_id, name in official.items())
    assert BLOCK_GEOMETRY["TQ1_0"] == (256, 54) and BLOCK_GEOMETRY["MXFP4"] == (32, 17)
    assert BLOCK_GEOMETRY["NVFP4"] == (64, 36) and BLOCK_GEOMETRY["Q1_0"] == (128, 18)

    def unknown(name: str, blocks: int, seed: int) -> tuple[str, list[int], int, bytes]:
        payload = bytes((seed * 31 + i * 7) % 251 + 1 for i in range(blocks * 70))
        return (name, [256, blocks], 99, payload)

    q8_block = q8_0_block()
    tensors = [
        ("token_embd.weight", [32, 4], 8, q8_block * 4),
        unknown("blk.0.attn_q.weight", 33, 1),
        unknown("blk.0.ffn_down.weight", 41, 2),
        ("blk.0.attn_norm.weight", [32, 2], 8, q8_block * 2),
        unknown("output.weight", 37, 3),
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        model = root / "future.gguf"
        twin = root / "twin.gguf"
        write_gguf(model, tensors=tensors, pad_tensors=True)
        write_gguf(twin, tensors=tensors, pad_tensors=True)
        gf = GGUFFile(model)
        assert gf.validate_bounds() == []
        assert (gf.inferred_types[0].block_elems, gf.inferred_types[0].block_bytes) == (256, 70)
        for deep in (False, True):
            report = analyze_path(str(model), ref_db={"models": {}, "bases": {}}, deep_verify=deep)
            assert report.axes.security_assessment.value == "no_known_indicators"
            assert report.dna_lineage.method_summary != "aborted_structure_anomaly"
            assert any("未知の量子化型 type99" in note for note in report.notes)
        stage2 = analyze_path(str(model), deep_verify=True)
        hashed = {row["name"]: row["blake2b"] for row in stage2.tensors_sample}
        assert hashed["output.weight"] == hashlib.blake2b(tensors[4][3], digest_size=16).hexdigest()
        for mode in ("stage1", "stage2_full"):
            result = compare_models(str(model), str(twin), mode=mode)
            assert result.identical_tensors == len(tensors) and result.modified_tensors == 0

        cut = root / "cut.gguf"
        blob = model.read_bytes()
        cut.write_bytes(blob[: len(blob) - 1200])
        cut_report = analyze_path(str(cut))
        assert cut_report.axes.security_assessment.value == "structure_anomaly"
        assert cut_report.dna_lineage.method_summary == "aborted_structure_anomaly"
        assert any("unknown-type tensor truncated" in note for note in cut_report.notes)

        forged = root / "forged.gguf"
        bloated = list(tensors)
        name, shape, type_id, payload = bloated[1]
        bloated[1] = (name, shape, type_id, payload * 2)
        write_gguf(forged, tensors=bloated, pad_tensors=True)
        forged_report = analyze_path(str(forged))
        assert forged_report.axes.security_assessment.value == "structure_anomaly"
        assert any("unknown-type density mismatch" in note for note in forged_report.notes)
    print("PROBE-26 OK")


def probe_27_ggml_q8_0_q4_0_block_layout() -> None:
    """Q8_0 / Q4_0 は ggml の block_q8_0 / block_q4_0（先頭 fp16 d）とニブル順どおりに復号する。"""
    import math

    from model_genome.parsers.gguf_reader import GGUFFile
    from model_genome.scan.dequant import dequant_row
    from tests.fixtures.gguf_builder import q8_0_block, write_gguf
    from tests.test_v09_dequant_vocab_probes import mapped, q4_0_reference_block

    q8_quants = [-128, 127] + list(range(-15, 15))
    q4_raw, q4_expected = q4_0_reference_block()
    # 旧実装が fp16 スケールと誤読していた末尾 2 B に 0x7C7C（fp16 で NaN）を置く。
    nan_tail = q8_0_block([1] * 30 + [0x7C, 0x7C], 0.5)
    with tempfile.TemporaryDirectory() as td:
        model = Path(td) / "layout.gguf"
        write_gguf(
            model,
            tensors=[
                ("blk.0.attn_q.weight", [32, 2], 8, q8_0_block(q8_quants, 0.25) + nan_tail),
                ("blk.0.attn_k.weight", [32, 1], 2, q4_raw),
            ],
            pad_tensors=True,
        )
        gf = GGUFFile(model)
        with mapped(model) as view:
            q8 = dequant_row("Q8_0", gf.read_tensor_slice(view, gf.tensors[0], 0, 68) or b"", 64)
            q4 = dequant_row("Q4_0", gf.read_tensor_slice(view, gf.tensors[1], 0, 18) or b"", 32)
        assert q8 == [q * 0.25 for q in q8_quants] + [0.5] * 30 + [62.0, 62.0], q8
        assert all(math.isfinite(x) for x in q8)
        assert q4 == q4_expected, q4
        assert analyze_path(str(model)).job["status"] == "completed"
    print("PROBE-27 OK")


def probe_28_v115_bypass_shards_iq4nl_nan() -> None:
    """Pickle/ZIP バイパス阻止・分割 GGUF 統合・IQ4_NL 復号・NaN/Inf の JSON 安全化を一括で確認する。"""
    import json
    import os
    import pickle
    import zipfile
    from collections import OrderedDict

    from fastapi.testclient import TestClient

    from model_genome.broker.app import app
    from model_genome.scan.dequant import KVALUES_IQ4NL, dequant_row
    from model_genome.scan.security import run_security_guard
    from model_genome.schema.report import Coverage, SecurityAssessment
    from tests.test_v115_bugfixes import _iq4_nl_reference_block, _nan_report, _write_shard_pair

    # protocol 0 の INST、STOP 後の連結 pickle、ZIP 内 data.pkl はいずれも旧スキャナを素通りしていた。
    assert not scan_pickle_bytes(b"(S'calc'\nios\nsystem\n.").ok
    joined = pickle.dumps({"ok": 1}, protocol=2) + b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00idt\x85R."
    assert any(hit.startswith("pickle#2:") for hit in scan_pickle_bytes(joined).hits)
    assert scan_pickle_bytes(pickle.dumps(OrderedDict(w=1), protocol=4)).ok
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        evil_zip = root / "evil.pt"
        with zipfile.ZipFile(evil_zip, "w") as archive:
            archive.writestr("archive/data.pkl", b"\x80\x02cnt\nsystem\nX\x01\x00\x00\x00x\x85R.")
        assert run_security_guard(evil_zip, None)[0] == SecurityAssessment.malicious_opcode_detected

        shards = _write_shard_pair(root)
        stage1 = analyze_path(str(shards[0]), ref_db={"models": {}, "bases": {}})
        assert stage1.metadata["tensor_count"] == 2, stage1.metadata
        stage2 = analyze_path(str(shards[0]), deep_verify=True, ref_db={})
        assert stage2.axes.coverage == Coverage.full_tensors
        assert {s["name"] for s in stage2.tensors_sample} == {"blk.0.attn_q.weight", "per_layer_token_embd.2.weight"}

        raw, expected = _iq4_nl_reference_block(0.5)
        assert dequant_row("IQ4_NL", raw, 32) == expected
        assert expected[0] == 0.5 * KVALUES_IQ4NL[0]

        previous = os.environ.get("LLM_DNA_MODELS_DIR")
        os.environ["LLM_DNA_MODELS_DIR"] = str(root)
        try:
            import model_genome.broker.app as broker

            original = broker.analyze_path
            broker.analyze_path = lambda _path: _nan_report()
            try:
                response = TestClient(app).post("/api/analyze", json={"path": str(shards[0])})
            finally:
                broker.analyze_path = original
            assert response.status_code == 200, response.text
            assert response.json()["layer_deltas"][0]["refusal_projection"] is None
            assert "NaN" not in (root / ".llm-dna-history.json").read_text(encoding="utf-8")
            json.loads((root / ".llm-dna-history.json").read_text(encoding="utf-8"))
        finally:
            if previous is None:
                os.environ.pop("LLM_DNA_MODELS_DIR", None)
            else:
                os.environ["LLM_DNA_MODELS_DIR"] = previous
    print("PROBE-28 OK")


def _install_probe_client_header() -> None:
    """Match the UI: state-changing calls carry ``X-Model-Genome-Request``."""
    from fastapi.testclient import TestClient

    original = TestClient.request

    def request(self, method, url, **kwargs):
        if str(method).upper() in {"POST", "PUT", "PATCH", "DELETE"}:
            headers = dict(kwargs.pop("headers", None) or {})
            headers.setdefault("X-Model-Genome-Request", "1")
            kwargs["headers"] = headers
        return original(self, method, url, **kwargs)

    TestClient.request = request


def main() -> int:
    _install_probe_client_header()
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
    probe_18_q4k_q6k_and_vocab_moe()
    probe_19_arbitrary_hidden_refusal()
    probe_20_enroll_exact_dna_then_delete()
    probe_21_export_and_history()
    probe_22_stage2_streaming_chunk_progress_cancel()
    probe_23_q2_0_geometry_and_overlap_warning()
    probe_24_stage2_job_lifecycle_and_listing()
    probe_25_persistent_log_and_crash_hooks()
    probe_26_unknown_quant_type_inference()
    probe_27_ggml_q8_0_q4_0_block_layout()
    probe_28_v115_bypass_shards_iq4nl_nan()
    print("ALL PROBES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())