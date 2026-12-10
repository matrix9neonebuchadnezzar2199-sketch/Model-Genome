from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import create_app
from model_genome.theta import manager as theta_manager


@pytest.fixture
def models_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    return tmp_path


def test_theta_catalog_api(models_tmp):
    client = TestClient(create_app())
    res = client.get("/api/settings/theta")
    assert res.status_code == 200
    body = res.json()
    assert body["models_dir"] == str(models_tmp)
    assert len(body["models"]) == 3
    assert all(not m["installed"] for m in body["models"])


def test_theta_download_and_delete(monkeypatch, models_tmp):
    def fake_download(url: str, dest: Path, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x" * 32)

    monkeypatch.setattr(theta_manager, "download_file", fake_download)

    job_id = theta_manager.start_download("theta-200M")
    import time

    for _ in range(50):
        job = theta_manager.get_download_job(job_id)
        assert job is not None
        if job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.05)
    job = theta_manager.get_download_job(job_id)
    assert job["status"] == "completed"
    root = models_tmp / "theta-200M"
    assert (root / "model" / "model.safetensors").is_file()
    assert (root / "population.parquet").is_file()

    catalog = theta_manager.list_catalog_with_status()
    row = next(m for m in catalog["models"] if m["variant_id"] == "theta-200M")
    assert row["installed"] is True

    theta_manager.delete_variant("theta-200M")
    assert not root.exists()