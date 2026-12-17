"""Phase 16: Theta sampling transparency and offline evaluate_theta (no weights)."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

from model_genome.scan import theta_adapter
from model_genome.theta import worker as theta_worker
from scripts.evaluate_theta import evaluate, main

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_f32_safetensors(path: Path, names: list[str]) -> None:
    tensors: dict[str, object] = {}
    offset = 0
    payload = bytearray()
    for name in names:
        nbytes = 4
        tensors[name] = {"dtype": "F32", "shape": [1], "data_offsets": [offset, offset + nbytes]}
        payload.extend(b"\x00\x00\x80\x3f")
        offset += nbytes
    header = json.dumps(tensors, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(payload))


def test_theta_sampling_dict_records_caps_and_actuals() -> None:
    sampling = theta_worker._theta_sampling_dict(
        sampled_tensors=2,
        sampled_bytes=1024,
        total_tensors=9,
        missing=["skipped.weight"],
    )
    assert sampling["sampled_tensors"] == 2
    assert sampling["sampled_bytes"] == 1024
    assert sampling["total_tensors"] == 9
    assert sampling["max_tensors"] == theta_worker._MAX_THETA_TENSORS
    assert sampling["max_bytes"] == theta_worker._MAX_THETA_BYTES
    assert sampling["limits"]["max_bytes"] == theta_worker._MAX_THETA_BYTES
    assert sampling["missing"] == ["skipped.weight"]


def test_encode_and_match_preserves_sampling_on_mock_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "w.safetensors"
    model.write_bytes(b"stub")
    sampling = theta_worker._theta_sampling_dict(
        sampled_tensors=1,
        sampled_bytes=16,
        total_tensors=4,
        missing=[],
    )

    def fake_load(*_args: object, **_kwargs: object) -> tuple[dict[str, object], int, dict[str, object]]:
        return ({"t": object()}, 16, sampling)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("mock theta unavailable")

    monkeypatch.setattr(theta_worker, "_load_capped_state", fake_load)
    monkeypatch.setattr(theta_worker, "_pipeline_cached", boom)
    panel = theta_worker.encode_and_match(model, tmp_path / "variant", "mock")
    assert panel["status"] == "unavailable"
    assert panel["sampling"]["sampled_tensors"] == 1
    assert panel["sampling"]["sampled_bytes"] == 16


def test_inprocess_theta_adapter_sampling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "t.safetensors"
    _write_f32_safetensors(target, ["w"])

    def fake_encode(*_a: object, **_k: object) -> dict[str, object]:
        return {
            "status": "ok",
            "reason": "mock",
            "neighbors": [],
            "latent_dim": 128,
            "sampling": {
                "sampled_tensors": 2,
                "sampled_bytes": 8,
                "total_tensors": 5,
                "max_tensors": 64,
                "max_bytes": 64 * 1024 * 1024,
            },
        }

    monkeypatch.setattr(theta_adapter, "encode_and_match", fake_encode)
    panel = theta_adapter._run_inprocess_theta(target, tmp_path, "v", None, None)
    assert panel.status == "ok"
    assert panel.sampling["sampled_tensors"] == 2
    assert panel.sampling["total_tensors"] == 5


def test_external_theta_adapter_sampling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "t.safetensors"
    _write_f32_safetensors(target, ["w"])
    script = tmp_path / "worker.py"
    script.write_text("", encoding="utf-8")
    monkeypatch.setattr(theta_adapter, "_theta_worker_script", lambda: script)

    panel_payload = {
        "status": "ok",
        "reason": "mock",
        "neighbors": [],
        "latent_dim": 128,
        "sampling": {"sampled_tensors": 1, "sampled_bytes": 4, "total_tensors": 1, "max_tensors": 64, "max_bytes": 1},
    }

    class FakeProc:
        returncode = 0
        stdin = None
        stdout = None
        stderr = None

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

    lines = [
        json.dumps({"event": "result", "panel": panel_payload}, ensure_ascii=False) + "\n",
    ]

    class _FakeStderr:
        def read(self, _n: int) -> str:
            return ""

    def fake_popen(_cmd: list[str], **kwargs: object) -> FakeProc:
        proc = FakeProc()
        proc.stdin = type("W", (), {"write": lambda _s, _d: None, "close": lambda _s: None})()
        proc.stdout = iter(lines)
        proc.stderr = _FakeStderr()
        return proc

    monkeypatch.setattr(theta_adapter.subprocess, "Popen", fake_popen)
    panel = theta_adapter._run_external_theta(sys.executable, target, tmp_path, "v", None, None)
    assert panel.sampling["sampled_tensors"] == 1


def test_evaluate_theta_metrics_and_unknown_exclusion(tmp_path: Path) -> None:
    preds = tmp_path / "p.jsonl"
    labels = tmp_path / "l.jsonl"
    preds.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "neighbors": [{"model_id": "x", "score": 1.0}, {"model_id": "y"}]}),
                json.dumps({"id": "b", "neighbors": [{"model_id": "z", "score": 0.1}]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    labels.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "true_model_id": "x"}),
                json.dumps({"id": "b", "true_model_id": "unknown"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    from scripts.evaluate_theta import _parse_labels, _parse_predictions, _read_jsonl

    predictions = _parse_predictions(_read_jsonl(preds))
    label_map = _parse_labels(_read_jsonl(labels))
    report = evaluate(predictions, label_map, k=5)
    m = report["metrics"]
    assert m["denominator"] == 1
    assert m["excluded_unknown_labels"] == 1
    assert m["top1_accuracy"] == 1.0
    assert m["topk_accuracy"] == 1.0
    assert "sampling" not in m


def test_evaluate_theta_no_labels_unknown_status() -> None:
    report = evaluate({"id1": ["a"]}, None, k=5)
    assert report["metrics"]["status"] == "unknown"
    assert report["metrics"]["reason"] == "no labels"
    assert "top1_accuracy" not in report["metrics"]


def test_evaluate_theta_zero_denominator_no_scores() -> None:
    report = evaluate({"x": ["a"]}, {"x": "unknown"}, k=5)
    assert report["metrics"]["denominator"] == 0
    assert "top1_accuracy" not in report["metrics"]
    assert "topk_accuracy" not in report["metrics"]


def test_evaluate_theta_malformed_exit(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    assert main(["--predictions", str(bad)]) == 1


def test_evaluate_theta_cli_roundtrip(tmp_path: Path) -> None:
    preds = tmp_path / "p.jsonl"
    labels = tmp_path / "l.jsonl"
    out = tmp_path / "out.json"
    preds.write_text(json.dumps({"id": "1", "neighbors": [{"model_id": "m"}]}) + "\n", encoding="utf-8")
    labels.write_text(json.dumps({"id": "1", "true_model_id": "m"}) + "\n", encoding="utf-8")
    rc = main(["--predictions", str(preds), "--labels", str(labels), "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["metrics"]["top1_accuracy"] == 1.0