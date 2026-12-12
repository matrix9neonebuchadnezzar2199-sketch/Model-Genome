"""v1.1.2 regression: Stage 2 streaming hash, chunk progress/cancel, job lifecycle, logging, Q2_0."""
from __future__ import annotations

import faulthandler
import logging
import mmap
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.parsers import tensor_io
from model_genome.parsers.gguf_reader import GGML_TYPES, GGUFFile, TensorInfo
from model_genome.scan import jobs
from model_genome.scan.dna_diff import scan_lineage
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.security import run_security_guard
from tests.fixtures.gguf_builder import q8_0_block, write_gguf, write_minimal_gguf

_Q8_0 = 8
_F32 = 0


def _q8_payload(n_blocks: int, seed: int) -> bytes:
    return b"".join(q8_0_block(bytes([(seed + i) % 251]) * 32) for i in range(n_blocks))


def _write_three_tensor_gguf(path: Path, *, big_f32_elems: int = 4096) -> None:
    write_gguf(
        path,
        tensors=[
            ("blk.0.attn_q.weight", [32, 2], _Q8_0, _q8_payload(2, 1)),
            ("blk.0.ffn_down.weight", [big_f32_elems], _F32, bytes(range(256)) * (big_f32_elems * 4 // 256)),
            ("output.weight", [32, 1], _Q8_0, _q8_payload(1, 7)),
        ],
    )


def _wait_status(job_id: str, wanted: set[str], timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    status = ""
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        status = job.status if job else ""
        if status in wanted:
            return status
        time.sleep(0.01)
    return status


@pytest.fixture
def models_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(root))
    return root


# --- Q2_0 / enum -----------------------------------------------------------


def test_q2_0_enum_and_block_geometry_match_ggml() -> None:
    # ggml.h: GGML_TYPE_Q2_0 = 42。ggml-common.h: block_q2_0 = fp16 d + qs[64/4] = 18B / 64 要素。
    assert GGML_TYPES[42] == "Q2_0"
    tensor = TensorInfo("blk.1.ffn_down_exps.weight", [640, 2560, 512], 42, "Q2_0", 0)
    # 実機 GGUF の隣接オフセット間隔 235,929,600B と一致すること。
    assert tensor.expected_bytes() == 235_929_600
    assert TensorInfo("odd", [32], 42, "Q2_0", 0).expected_bytes() is None


# --- overlap detection -----------------------------------------------------


def test_overlap_warning_is_note_not_anomaly(tmp_path: Path) -> None:
    model = tmp_path / "overlap.gguf"
    # 宣言は 2 ブロック（68B）だが実体は 1 ブロック。次のテンソルに 34B 食い込む。
    write_gguf(
        model,
        tensors=[
            ("blk.0.attn_q.weight", [32, 2], _Q8_0, _q8_payload(1, 1)),
            ("blk.0.attn_k.weight", [32, 2], _Q8_0, _q8_payload(2, 3)),
        ],
    )
    gf = GGUFFile(model)
    assert gf.validate_bounds() == []
    warnings = gf.overlap_warnings()
    assert len(warnings) == 1
    assert "blk.0.attn_q.weight" in warnings[0] and "34 bytes" in warnings[0]
    assessment, notes = run_security_guard(model, None)
    assert assessment.value != "structure_anomaly"
    assert any("tensor overlap" in note for note in notes)


def test_no_overlap_warning_for_packed_file(tmp_path: Path) -> None:
    model = tmp_path / "packed.gguf"
    _write_three_tensor_gguf(model)
    assert GGUFFile(model).overlap_warnings() == []


# --- streaming hash --------------------------------------------------------


def test_stream_digest_equals_mmap_digest(tmp_path: Path) -> None:
    model = tmp_path / "digest.gguf"
    _write_three_tensor_gguf(model)
    gf = GGUFFile(model)
    with model.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for tensor in gf.tensors:
            assert gf.blake2b_tensor_stream(fh, tensor) == gf.blake2b_tensor(mm, tensor)


def test_stream_rejects_past_eof_span(tmp_path: Path) -> None:
    model = tmp_path / "trunc.gguf"
    write_minimal_gguf(model)
    model.write_bytes(model.read_bytes()[:-10])
    gf = GGUFFile(model)
    with model.open("rb") as fh:
        assert gf.blake2b_tensor_stream(fh, gf.tensors[0]) is None


def test_deep_verify_never_hashes_through_mmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "deep.gguf"
    _write_three_tensor_gguf(model)
    stage1 = analyze_path(str(model))

    def forbidden(self: GGUFFile, mm: object, tensor: TensorInfo) -> str:
        raise AssertionError(f"Stage 2 used mmap hashing for {tensor.name}")

    monkeypatch.setattr(GGUFFile, "blake2b_tensor", forbidden)
    stage2 = analyze_path(str(model), deep_verify=True)
    assert stage2.analysis_stage == "stage2_full"
    # 小さいファイルは Stage 1 でも全量ハッシュなので、同じダイジェストになる。
    assert {s["name"]: s["blake2b"] for s in stage2.tensors_sample} == {
        s["name"]: s["blake2b"] for s in stage1.tensors_sample
    }


def test_deep_progress_fires_per_chunk_inside_one_tensor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 26.8GB の単一テンソル（第 2 シャード）を 64B チャンクで縮小再現する。
    monkeypatch.setattr(tensor_io, "_READ_CHUNK", 64)
    model = tmp_path / "single.gguf"
    write_gguf(model, tensors=[("per_layer_token_embd.weight", [1024], _F32, bytes(4096))])
    gf = GGUFFile(model)
    events: list[tuple[float, int, str]] = []
    with model.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        scan_lineage(model, mm, gf, ref_db={}, deep_verify=True, on_progress=lambda *a: events.append(a))
    assert len(events) == 4096 // 64
    done = [bytes_done for _pct, bytes_done, _label in events]
    assert done == sorted(done) and done[-1] == 4096
    assert all(label == "per_layer_token_embd.weight" for _p, _b, label in events)
    assert 1.0 <= events[0][0] < events[-1][0] <= 99.0


def test_deep_cancel_stops_mid_tensor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tensor_io, "_READ_CHUNK", 64)
    model = tmp_path / "cancel.gguf"
    write_gguf(model, tensors=[("per_layer_token_embd.weight", [1024], _F32, bytes(4096))])
    gf = GGUFFile(model)
    seen: list[int] = []
    with model.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        with pytest.raises(InterruptedError):
            scan_lineage(
                model,
                mm,
                gf,
                ref_db={},
                deep_verify=True,
                on_progress=lambda _pct, done, _label: seen.append(done),
                cancel_check=lambda: len(seen) >= 5,
            )
    assert seen[-1] == 5 * 64


def test_deep_enroll_uses_streaming(models_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from model_genome.references.store import enroll_model

    model = models_tmp / "ref.gguf"
    _write_three_tensor_gguf(model)
    monkeypatch.setattr(
        GGUFFile, "blake2b_tensor", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("mmap hash"))
    )
    out = enroll_model(str(model), "test/ref", deep=True)
    assert out["tensor_hashes"] == 3


# --- job lifecycle ---------------------------------------------------------


def test_failed_job_reports_exception_type_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    model = tmp_path / "m.gguf"
    write_minimal_gguf(model)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise MemoryError()

    monkeypatch.setattr(jobs, "analyze_path", boom)
    with caplog.at_level(logging.INFO, logger="model_genome.scan.jobs"):
        job_id = jobs.start_deep_analyze(str(model))
        assert _wait_status(job_id, {"failed"}) == "failed"
    job = jobs.get_job(job_id)
    assert job is not None and job.error == "MemoryError"
    messages = [record.getMessage() for record in caplog.records]
    assert any("start" in m and job_id in m for m in messages)
    assert any(record.exc_info and record.exc_info[0] is MemoryError for record in caplog.records)
    assert any("failed" in m and job_id in m for m in messages)


def test_error_text_keeps_type_and_message() -> None:
    assert jobs._describe_error(OSError("disk gone")) == "OSError: disk gone"
    assert jobs._describe_error(MemoryError()) == "MemoryError"


def test_cancelling_job_blocks_new_job_until_thread_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "m.gguf"
    write_minimal_gguf(model)
    entered = threading.Event()
    release = threading.Event()

    def slow_to_stop(*_args: object, **_kwargs: object) -> None:
        # キャンセルに気づくまで時間がかかる処理（巨大テンソルの途中など）を模す。
        entered.set()
        release.wait(5.0)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(jobs, "analyze_path", slow_to_stop)
    job_id = jobs.start_deep_analyze(str(model))
    try:
        assert entered.wait(3.0)
        assert jobs.cancel_job(job_id) is True
        assert jobs.get_job(job_id).status == "cancelling"
        assert jobs.cancel_job(job_id) is True
        with pytest.raises(jobs.JobBusyError):
            jobs.start_deep_analyze(str(model))
        release.set()
        assert _wait_status(job_id, {"cancelled"}) == "cancelled"
        monkeypatch.setattr(jobs, "analyze_path", lambda *_a, **_k: (_ for _ in ()).throw(InterruptedError()))
        next_id = jobs.start_deep_analyze(str(model))
        assert _wait_status(next_id, {"cancelled"}) == "cancelled"
    finally:
        release.set()
        jobs.cancel_job(job_id)


def test_completed_stage2_is_recorded_and_listed(models_tmp: Path) -> None:
    from model_genome.broker.app import app
    from model_genome.history import list_entries

    model = models_tmp / "deep.gguf"
    _write_three_tensor_gguf(model)
    job_id = jobs.start_deep_analyze(str(model))
    assert _wait_status(job_id, {"completed", "failed"}) == "completed", jobs.get_job(job_id).error
    entries = list_entries()
    assert entries and Path(entries[0]["path"]).resolve() == model.resolve()
    client = TestClient(app)
    body = client.get("/api/jobs").json()
    row = next(item for item in body["jobs"] if item["job_id"] == job_id)
    assert row["status"] == "completed"
    assert [Path(p).resolve() for p in row["target_paths"]] == [model.resolve()]
    assert "result" not in row
    assert client.get(f"/api/jobs/{job_id}").json()["result"]["analysis_stage"] == "stage2_full"


# --- logging ---------------------------------------------------------------


def test_setup_logging_writes_file_hooks_and_faulthandler(models_tmp: Path) -> None:
    from model_genome import applog

    was_enabled = faulthandler.is_enabled()
    path = applog.setup_logging()
    try:
        assert path == models_tmp / "model-genome.log"
        assert applog.setup_logging() == path
        handler = applog._handler
        assert handler is not None
        assert handler.maxBytes == 2 * 1024 * 1024 and handler.backupCount == 2
        assert faulthandler.is_enabled()
        assert (models_tmp / "model-genome-crash.log").is_file()
        worker = threading.Thread(target=lambda: 1 / 0, name="boom-thread")
        worker.start()
        worker.join()
        handler.flush()
        text = path.read_text(encoding="utf-8")
        assert "start Model-Genome" in text
        assert "uncaught exception in thread boom-thread" in text
        assert "ZeroDivisionError" in text
    finally:
        applog.teardown_logging()
        if was_enabled:
            faulthandler.enable()


# --- window close guard ----------------------------------------------------


def test_window_close_guard_asks_only_with_active_job() -> None:
    from model_genome.cli import _decide_close

    asked: list[bool] = []
    cancelled: list[bool] = []

    def ask_no() -> bool:
        asked.append(True)
        return False

    def cancel_all() -> list[str]:
        cancelled.append(True)
        return ["j"]

    assert _decide_close([], requested_by_api=False, ask=ask_no, cancel_all=cancel_all) is True
    assert not asked
    assert _decide_close(["j"], requested_by_api=False, ask=ask_no, cancel_all=cancel_all) is False
    assert asked and not cancelled
    assert _decide_close(["j"], requested_by_api=False, ask=lambda: True, cancel_all=cancel_all) is True
    assert cancelled
    asked.clear()
    assert _decide_close(["j"], requested_by_api=True, ask=ask_no, cancel_all=cancel_all) is True
    assert not asked


# --- frontend polling (node) -----------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_poll_job_behaviour_in_node() -> None:
    harness = Path(__file__).parent / "js" / "poll_job_harness.js"
    proc = subprocess.run(
        ["node", str(harness)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("ok ") == 7
