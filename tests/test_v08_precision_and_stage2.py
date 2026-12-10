"""v0.8.0/v0.8.1 regression: precision, stage2 cancel, theta progress, concurrency guard."""
from __future__ import annotations

import json
import struct
import threading
import time
from pathlib import Path

import pytest

from model_genome.scan.compare import compare_models
from model_genome.scan.jobs import cancel_job, get_job, start_deep_compare
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.theta_adapter import run_theta_panel
from tests.fixtures.gguf_builder import q8_0_block, write_minimal_gguf


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: Path, *, architecture: str | None) -> None:
    """One Q8_0 tensor. Omit ``general.architecture`` when ``architecture`` is None."""
    kv: list[tuple[str, str]] = []
    if architecture is not None:
        kv.append(("general.architecture", architecture))
    header = bytearray()
    header += struct.pack("<I", 0x46554747)
    header += struct.pack("<IQQ", 3, 1, len(kv))
    for key, value in kv:
        header += _pack_str(key)
        header += struct.pack("<I", 8)
        header += _pack_str(value)
    header += _pack_str("blk.0.attn_q.weight")
    header += struct.pack("<I", 2)
    header += struct.pack("<QQ", 1, 32)
    header += struct.pack("<IQ", 8, 0)  # Q8_0
    pad = (32 - (len(header) % 32)) % 32
    header += b"\x00" * pad
    path.write_bytes(bytes(header) + q8_0_block())


def _write_dflash2(path: Path) -> None:
    """Draft-module safetensors. Offsets stay inside the 12-byte payload."""
    header_obj = {
        "__metadata__": {"format": "strata-dflash2-q1"},
        "fc.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "candidate_selector.hidden_projection.weight": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [4, 8],
        },
        "layers.0.self_attn.k_proj.weight": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [8, 12],
        },
    }
    header = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 12)


def test_truncated_tensor_aborts_dna_fallback(tmp_path: Path) -> None:
    # ヘッダは解析できるがテンソル本体が EOF を越える。拡張子も未完了ダウンロード。
    model = tmp_path / "broken.gguf.part"
    write_minimal_gguf(model)
    blob = model.read_bytes()
    assert len(blob) > 48
    model.write_bytes(blob[:-10])
    report = analyze_path(str(model))
    assert report.axes.security_assessment.value == "structure_anomaly"
    assert report.dna_lineage.primary_match is None
    assert report.dna_lineage.method_summary == "aborted_structure_anomaly"


def test_secondary_shard_borrows_architecture(tmp_path: Path) -> None:
    shard1 = tmp_path / "m-00001-of-00002.gguf"
    shard2 = tmp_path / "m-00002-of-00002.gguf"
    _write_gguf(shard1, architecture="qwen4exp")
    _write_gguf(shard2, architecture=None)
    report = analyze_path(str(shard2))
    assert report.metadata["architecture"] == "qwen4exp"
    assert report.metadata["shard_role"] == "secondary_shard"


def test_dflash2_is_draft_module_not_added_layer(tmp_path: Path) -> None:
    model = tmp_path / "draft.safetensors"
    _write_dflash2(model)
    report = analyze_path(str(model))
    assert report.security_inspection.added_layers_status == "clean"
    assert report.dna_lineage.method_summary == "draft_module"
    assert report.dna_lineage.primary_match is not None
    assert report.dna_lineage.primary_match.startswith("draft/")


def test_stage2_progress_and_cancel(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    write_minimal_gguf(left)
    write_minimal_gguf(right)
    calls: list[object] = []

    def on_progress(*args: object, **kwargs: object) -> None:
        calls.append(args or kwargs or True)

    result = compare_models(
        str(left),
        str(right),
        mode="stage2_full",
        on_progress=on_progress,
        cancel_check=lambda: False,
    )
    assert len(calls) > 0
    assert result.analysis_stage == "stage2_full"

    with pytest.raises(InterruptedError):
        compare_models(
            str(left),
            str(right),
            mode="stage2_full",
            on_progress=on_progress,
            cancel_check=lambda: True,
        )


def test_start_deep_compare_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from model_genome.scan import jobs

    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    write_minimal_gguf(left)
    write_minimal_gguf(right)
    entered = threading.Event()
    finished = threading.Event()

    def blocking(*_args: object, **kwargs: object) -> None:
        try:
            entered.set()
            cancel_check = kwargs.get("cancel_check")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if callable(cancel_check) and cancel_check():
                    raise InterruptedError("cancelled")
                time.sleep(0.01)
            raise AssertionError("cancel_check was not signaled")
        finally:
            finished.set()

    monkeypatch.setattr(jobs, "compare_models", blocking)
    job_id = start_deep_compare(str(left), str(right))
    assert entered.wait(2.0)
    assert cancel_job(job_id) is True
    assert finished.wait(3.0)
    # v1.1.2: スレッドが抜けるまでは cancelling。終端の cancelled を待つ。
    deadline = time.monotonic() + 3.0
    job = get_job(job_id)
    while job is not None and job.status != "cancelled" and time.monotonic() < deadline:
        time.sleep(0.01)
        job = get_job(job_id)
    assert job is not None
    assert job.status == "cancelled"


def test_theta_panel_gguf_skip_and_safetensors_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from model_genome.scan import theta_adapter

    gguf = tmp_path / "m.gguf"
    write_minimal_gguf(gguf)
    weights = tmp_path / "w.safetensors"
    _write_dflash2(weights)

    monkeypatch.setattr(
        theta_adapter,
        "diagnose_theta_gate",
        lambda: {"available": False, "reason": "missing", "model_version": None},
    )
    assert run_theta_panel(gguf, "gguf").status == "unavailable"

    monkeypatch.setattr(
        theta_adapter,
        "diagnose_theta_gate",
        lambda: {"available": True, "reason": None, "model_version": "theta-1B"},
    )
    assert run_theta_panel(gguf, "gguf").status == "skipped"
    ready = run_theta_panel(weights, "safetensors", deep_verify=False)
    assert ready.status == "ready"


def test_stage2_safetensors_oob_offset_does_not_hang_or_fake_match(tmp_path: Path) -> None:
    hdr = json.dumps(
        {
            "bad.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 10**12]},
        }
    ).encode("utf-8")
    raw = struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16)
    a = tmp_path / "oob_a.safetensors"
    b = tmp_path / "oob_b.safetensors"
    a.write_bytes(raw)
    b.write_bytes(raw)

    res = compare_models(str(a), str(b), mode="stage2_full")
    assert res.identical_tensors == 0
    assert any("past EOF" in n for n in res.notes)


def test_deep_analyze_returns_409_while_stage2_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """実行中の Stage 2 へ重ねた deep-analyze は HTTP 409。キャンセル後は再受付する。"""
    from fastapi.testclient import TestClient

    from model_genome.broker.app import app
    from model_genome.scan import jobs

    model = tmp_path / "guard.gguf"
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

    monkeypatch.setattr(jobs, "analyze_path", blocking)
    client = TestClient(app)
    job_ids: list[str] = []
    try:
        first = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
        assert first.status_code == 200, first.text
        job_id = first.json()["job_id"]
        job_ids.append(job_id)
        assert entered.wait(3.0)
        second = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
        assert second.status_code == 409, second.text
        assert "Stage 2" in str(second.json().get("detail") or "")
        assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
        deadline = time.monotonic() + 3.0
        status = ""
        while time.monotonic() < deadline:
            status = client.get(f"/api/jobs/{job_id}").json()["status"]
            if status in ("cancelled", "completed", "failed"):
                break
            time.sleep(0.02)
        assert status == "cancelled"
        entered.clear()
        third = client.post("/api/jobs/deep-analyze", json={"path": str(model)})
        assert third.status_code == 200, third.text
        third_id = third.json()["job_id"]
        job_ids.append(third_id)
        assert entered.wait(3.0)
        assert client.post(f"/api/jobs/{third_id}/cancel").status_code == 200
        deadline = time.monotonic() + 3.0
        status = ""
        while time.monotonic() < deadline:
            status = client.get(f"/api/jobs/{third_id}").json()["status"]
            if status == "cancelled":
                break
            time.sleep(0.02)
        assert status == "cancelled"
    finally:
        for jid in job_ids:
            jobs.cancel_job(jid)


def test_stage2_safetensors_theta_progress_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """safetensors の Stage 2 は Theta に進捗とキャンセルを渡し、中断は InterruptedError のまま返す。"""
    from model_genome.scan import pipeline as pipeline_mod
    from model_genome.schema.report import ThetaPanel

    weights = tmp_path / "weights.safetensors"
    _write_dflash2(weights)
    captured: dict[str, object] = {}

    def spy(
        path: Path,
        fmt: str,
        *,
        deep_verify: bool = False,
        on_progress: object = None,
        cancel_check: object = None,
        **_extra: object,
    ) -> ThetaPanel:
        captured["fmt"] = fmt
        captured["deep_verify"] = deep_verify
        captured["on_progress"] = on_progress
        captured["cancel_check"] = cancel_check
        captured["path"] = path
        if callable(on_progress):
            on_progress(40.0, 8, "theta")
        if callable(cancel_check) and cancel_check():
            raise InterruptedError("cancelled")
        return ThetaPanel(status="ok", reason="stub", neighbors=[])

    monkeypatch.setattr(pipeline_mod, "run_theta_panel", spy)
    seen: list[object] = []

    def on_progress(*args: object, **kwargs: object) -> None:
        seen.append(args or kwargs or True)

    report = analyze_path(
        str(weights),
        deep_verify=True,
        on_progress=on_progress,
        cancel_check=lambda: False,
    )
    assert captured["fmt"] == "safetensors"
    assert captured["deep_verify"] is True
    assert captured["on_progress"] is on_progress
    assert callable(captured["cancel_check"])
    assert captured["cancel_check"]() is False
    assert seen, "on_progress was not forwarded into Theta"
    assert report.theta is not None
    assert report.theta.status == "ok"

    with pytest.raises(InterruptedError):
        analyze_path(
            str(weights),
            deep_verify=True,
            on_progress=on_progress,
            cancel_check=lambda: True,
        )


def test_spoofed_dflash_metadata_alone_not_trusted(tmp_path: Path) -> None:
    hdr = json.dumps(
        {
            "__metadata__": {"format": "strata-dflash2-q1"},
            "custom_inject.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    p = tmp_path / "spoof.safetensors"
    p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 8))

    res = analyze_path(str(p))
    assert res.metadata.get("model_role") != "draft_speculative_module"
    assert res.security_inspection.added_layers_status == "warning"
