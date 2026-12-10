"""Portable layout: models directory listing, relative paths, frozen roots."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import struct
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome import paths
from model_genome.broker.app import app
from model_genome.cli import _port_arg
from model_genome.file_dialog import OPENFILENAMEW, _resolve_initial_dir
from model_genome.guard.file_guard import FULL_HASH_LIMIT, GuardedHandle
from tests.fixtures.gguf_builder import write_minimal_gguf


def test_api_models_lists_gguf_and_skips_readme(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    (tmp_path / "demo.gguf").write_bytes(b"GGUF-not-a-real-header")
    (tmp_path / "README.txt").write_text("place models here\n", encoding="utf-8")

    response = TestClient(app).get("/api/models")
    assert response.status_code == 200
    body = response.json()
    assert Path(body["models_dir"]).resolve() == tmp_path.resolve()
    names = [item["name"] for item in body["files"]]
    assert names == ["demo.gguf"]
    listed = body["files"][0]
    assert listed["ext"] == ".gguf"
    assert listed["rel_path"] == "demo.gguf"
    assert listed["size_bytes"] == (tmp_path / "demo.gguf").stat().st_size
    assert "README.txt" not in names


def test_analyze_relative_path_inside_models_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "model.gguf"
    write_minimal_gguf(model)
    client = TestClient(app)

    relative = client.post("/api/analyze", json={"path": "model.gguf"})
    assert relative.status_code == 200
    assert relative.json()["job"]["status"] == "completed"

    absolute = client.post("/api/analyze", json={"path": str(model.resolve())})
    assert absolute.status_code == 200


def test_analyze_rejects_models_dir_escape(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    client = TestClient(app)
    escaped = client.post("/api/analyze", json={"path": "../escape.gguf"})
    assert escaped.status_code == 400
    assert escaped.json()["detail"] == "path escapes models directory"

    compared = client.post(
        "/api/compare",
        json={"path_a": "../escape.gguf", "path_b": "other.gguf"},
    )
    assert compared.status_code == 400
    assert compared.json()["detail"] == "path escapes models directory"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
def test_list_model_files_skips_junctions(tmp_path: Path, monkeypatch) -> None:
    import _winapi

    models = tmp_path / "models"
    outside = tmp_path / "outside"
    models.mkdir()
    outside.mkdir()
    (models / "ok.gguf").write_bytes(b"x")
    (outside / "leak.gguf").write_bytes(b"x")
    _winapi.CreateJunction(str(outside), str(models / "jout"))
    _winapi.CreateJunction(str(models), str(models / "loop"))
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(models))

    listed = [item["rel_path"] for item in paths.list_model_files(limit=1000)]
    assert listed == ["ok.gguf"]
    with pytest.raises(ValueError):
        paths.resolve_model_path("jout/leak.gguf")


@pytest.mark.parametrize("raw", ["0", "-1", "65536", "abc"])
def test_port_arg_rejects_out_of_range(raw: str) -> None:
    with pytest.raises((argparse.ArgumentTypeError, ValueError)):
        _port_arg(raw)


def test_frozen_bundle_root_and_app_root(tmp_path: Path, monkeypatch) -> None:
    repo = Path(__file__).resolve().parents[1]
    assert paths.is_frozen() is False
    assert paths.bundle_root() == repo
    assert paths.app_root() == repo

    bundle = tmp_path / "_MEIPASS"
    bundle.mkdir()
    exe = tmp_path / "dist" / "Model-Genome.exe"
    exe.parent.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe), raising=False)
    monkeypatch.delenv("LLM_DNA_MODELS_DIR", raising=False)

    assert paths.is_frozen() is True
    assert paths.bundle_root() == bundle
    assert paths.app_root() == exe.resolve().parent
    assert paths.bundle_root() != paths.app_root()
    assert paths.web_dir() == bundle / "web"
    assert paths.references_dir() == bundle / "data" / "references"
    assert paths.pyproject_path() == bundle / "pyproject.toml"
    assert paths.models_dir() == exe.resolve().parent / "models"


def test_api_pick_file_returns_selected_path(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str | None] = {}

    def fake(*, initial_dir: str | None = None, title: str = "分析対象モデルを選択") -> str:
        seen["initial_dir"] = initial_dir
        seen["title"] = title
        return r"D:\models\demo.gguf"

    monkeypatch.setattr("model_genome.file_dialog.pick_model_file", fake)
    response = TestClient(app).post(
        "/api/pick-file",
        json={"initial_dir": r"D:\models", "title": "モデルを選択"},
    )
    assert response.status_code == 200
    assert response.json() == {"path": r"D:\models\demo.gguf", "cancelled": False}
    assert seen == {"initial_dir": r"D:\models", "title": "モデルを選択"}


def test_api_pick_file_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("model_genome.file_dialog.pick_model_file", lambda **_kwargs: None)
    response = TestClient(app).post("/api/pick-file", json={})
    assert response.status_code == 200
    assert response.json() == {"path": None, "cancelled": True}


def test_api_pick_file_maps_dialog_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(**_kwargs):
        raise NotImplementedError("native file dialog is only supported on Windows")

    monkeypatch.setattr("model_genome.file_dialog.pick_model_file", unavailable)
    missing = TestClient(app).post("/api/pick-file", json={})
    assert missing.status_code == 501
    assert missing.json()["detail"] == "native file dialog is only supported on Windows"

    def failed(**_kwargs):
        raise RuntimeError("file dialog failed: code=0x1")

    monkeypatch.setattr("model_genome.file_dialog.pick_model_file", failed)
    broken = TestClient(app).post("/api/pick-file", json={})
    assert broken.status_code == 500
    assert broken.json()["detail"] == "file dialog failed: code=0x1"


def test_openfilenamew_matches_msvc_layout() -> None:
    pointer = ctypes.sizeof(ctypes.c_void_p)
    if pointer == 8:
        assert ctypes.sizeof(OPENFILENAMEW) == 152
        assert OPENFILENAMEW.lpstrFile.offset == 48
        assert OPENFILENAMEW.Flags.offset == 96
        assert OPENFILENAMEW.FlagsEx.offset == 148
    elif pointer == 4:
        assert ctypes.sizeof(OPENFILENAMEW) == 88
        assert OPENFILENAMEW.lpstrFile.offset == 28
        assert OPENFILENAMEW.Flags.offset == 52
        assert OPENFILENAMEW.FlagsEx.offset == 84
    else:
        pytest.fail(f"unexpected pointer size {pointer}")


def test_resolve_initial_dir_existing_path(tmp_path: Path) -> None:
    model = tmp_path / "a.gguf"
    model.write_bytes(b"x")
    nested = tmp_path / "sub"
    nested.mkdir()
    assert _resolve_initial_dir(str(model)) == str(model.parent)
    assert _resolve_initial_dir(str(nested)) == str(nested)


def test_resolve_initial_dir_prefers_models_with_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = tmp_path / "models"
    weights.mkdir()
    (weights / "README.txt").write_text("notes\n", encoding="utf-8")
    (weights / "a.gguf").write_bytes(b"x")
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(weights))
    monkeypatch.setattr("model_genome.file_dialog._STRATA_MODELS", tmp_path / "strata")
    assert _resolve_initial_dir(None) == str(weights)
    assert _resolve_initial_dir(str(tmp_path / "missing.gguf")) == str(weights)


def test_resolve_initial_dir_falls_through_to_strata_then_empty_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "models"
    weights.mkdir()
    (weights / "README.txt").write_text("place models here\n", encoding="utf-8")
    strata = tmp_path / "strata"
    strata.mkdir()
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(weights))
    monkeypatch.setattr("model_genome.file_dialog._STRATA_MODELS", strata)
    assert _resolve_initial_dir(None) == str(strata)

    monkeypatch.setattr("model_genome.file_dialog._STRATA_MODELS", tmp_path / "absent-strata")
    assert _resolve_initial_dir(None) == str(weights)

    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path / "missing"))
    assert _resolve_initial_dir(None) is None


def _boundary_sha256(path: Path) -> str:
    """Independent head + centered middle + tail + size digest."""
    size = path.stat().st_size
    head_n = 16 * 1024 * 1024
    mid_n = 8 * 1024 * 1024
    tail_n = 16 * 1024 * 1024
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(head_n))
        handle.seek((size // 2) - (mid_n // 2))
        digest.update(handle.read(mid_n))
        handle.seek(size - tail_n)
        digest.update(handle.read(tail_n))
    digest.update(struct.pack("<Q", size))
    return digest.hexdigest()


def _allocate(path: Path, size: int) -> None:
    with path.open("wb") as handle:
        handle.seek(size - 1)
        handle.write(b"\0")


def test_file_guard_hash_mode_full_for_small_file(tmp_path: Path) -> None:
    target = tmp_path / "small.gguf"
    payload = b"GGUF-small-guard"
    target.write_bytes(payload)
    handle = GuardedHandle.open(target)
    try:
        report = handle.verify_unchanged()
    finally:
        handle.close()
    assert report["unchanged"] is True
    assert report["hash_mode"] == "full"
    assert report["size"] == len(payload)
    assert report["before_sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["after_sha256"] == report["before_sha256"]


def test_file_guard_hash_mode_full_at_limit(tmp_path: Path) -> None:
    target = tmp_path / "limit.bin"
    _allocate(target, FULL_HASH_LIMIT)
    handle = GuardedHandle.open(target)
    try:
        report = handle.verify_unchanged()
    finally:
        handle.close()
    assert report["unchanged"] is True
    assert report["hash_mode"] == "full"
    assert report["size"] == FULL_HASH_LIMIT


def test_file_guard_hash_mode_sampled_over_limit(tmp_path: Path) -> None:
    target = tmp_path / "huge.gguf"
    size = FULL_HASH_LIMIT + 4096
    _allocate(target, size)
    mid_at = (size // 2) - (4 * 1024 * 1024)
    with target.open("r+b") as handle:
        handle.seek(0)
        handle.write(b"\x11")
        handle.seek(mid_at)
        handle.write(b"\x22")
        handle.seek(size - 1)
        handle.write(b"\x33")

    handle = GuardedHandle.open(target)
    try:
        report = handle.verify_unchanged()
    finally:
        handle.close()
    assert report["unchanged"] is True
    assert report["hash_mode"] == "sampled_40mb"
    assert report["size"] == size
    assert report["before_sha256"] == _boundary_sha256(target)
    assert report["after_sha256"] == report["before_sha256"]

    with target.open("r+b") as raw:
        raw.seek(size - 1)
        raw.write(b"\x44")
    again = GuardedHandle.open(target)
    try:
        changed = again.verify_unchanged()
    finally:
        again.close()
    assert changed["hash_mode"] == "sampled_40mb"
    assert changed["unchanged"] is True
    assert changed["before_sha256"] == _boundary_sha256(target)
    assert changed["before_sha256"] != report["before_sha256"]


def test_shutdown_endpoint_invokes_hook():
    import threading
    from model_genome.broker.app import create_app, register_shutdown_hook

    fired = threading.Event()
    register_shutdown_hook(fired.set)
    try:
        client = TestClient(create_app())
        r = client.post("/api/shutdown")
        assert r.status_code == 200
        assert r.json()["status"] == "shutting_down"
        assert fired.wait(timeout=2.0) is True
    finally:
        register_shutdown_hook(None)


def test_configure_utf8_stdio_handles_none(monkeypatch):
    from model_genome import cli

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    cli._configure_utf8_stdio()
    assert sys.stdout is not None
    assert sys.stderr is not None
    # Close opened devnull streams cleanly before monkeypatch restores originals
    sys.stdout.close()
    sys.stderr.close()


def test_styles_css_has_no_undefined_err_var():
    css = (Path(__file__).resolve().parents[1] / "web" / "styles.css").read_text(encoding="utf-8")
    assert "var(--err)" not in css
    assert "var(--danger)" in css


def test_pick_via_webview_prefers_active_window(monkeypatch):
    import types
    from model_genome import file_dialog

    class _FakeWin:
        def create_file_dialog(self, kind, **kwargs):
            return ("H:\\Strata-data\\models\\demo.gguf",)

    fake_webview = types.SimpleNamespace(
        windows=[_FakeWin()],
        FileDialog=types.SimpleNamespace(OPEN=10),
    )
    monkeypatch.setitem(sys.modules, "webview", fake_webview)
    picked = file_dialog.pick_model_file()
    assert picked == "H:\\Strata-data\\models\\demo.gguf"


def test_diagnose_theta_gate_models_dir_states(tmp_path, monkeypatch):
    from model_genome.scan import theta_adapter

    monkeypatch.delenv("LLM_DNA_THETA_CACHE", raising=False)
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(theta_adapter, "_wsl_theta_installed", lambda: False)

    # 1) Empty models dir -> missing
    st_missing = theta_adapter.diagnose_theta_gate()
    assert st_missing["runtime_state"] == "missing"
    assert st_missing["available"] is False
    assert "未配置" in str(st_missing["display_label"])

    # 2) Stage theta-1B files without runtime -> staged_no_runtime
    tdir = tmp_path / "theta-1B"
    (tdir / "model").mkdir(parents=True)
    (tdir / "preprocessing").mkdir(parents=True)
    (tdir / "model" / "model.safetensors").write_bytes(b"stub")
    (tdir / "preprocessing" / "lape.safetensors").write_bytes(b"stub")
    (tdir / "population.parquet").write_bytes(b"stub")
    st_staged = theta_adapter.diagnose_theta_gate()
    assert st_staged["runtime_state"] == "staged_no_runtime"
    assert st_staged["model_version"] == "theta-1B"
    assert "theta-1B" in str(st_staged["display_label"])

    # 3) With runtime installed -> running
    monkeypatch.setattr(theta_adapter, "_wsl_theta_installed", lambda: True)
    st_running = theta_adapter.diagnose_theta_gate()
    assert st_running["runtime_state"] == "running"
    assert st_running["available"] is True
    assert st_running["display_label"] == "Theta (theta-1B) 起動中"
