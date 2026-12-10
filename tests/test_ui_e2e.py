"""DNA-004 / DNA-010: served shell, version injection, seven views, drawer tabs."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.version import get_version
from tests.fixtures.gguf_builder import write_minimal_gguf

_ROOT = Path(__file__).resolve().parents[1]
_SEVEN_VIEWS = (
    "view-overview",
    "view-architecture",
    "view-dna",
    "view-security",
    "view-experts",
    "view-layers",
    "view-patches",
)
_DRAWER_TABS = ("detail", "evidence", "lineage")


def _read(name: str) -> str:
    return (_ROOT / "web" / name).read_text(encoding="utf-8")


def test_index_has_version_seven_views_and_drawer_tabs() -> None:
    html = _read("index.html")
    assert 'id="app-version"' in html
    assert 'class="version"' in html
    for view_id in _SEVEN_VIEWS:
        assert f'id="{view_id}"' in html
    assert html.count('id="view-') == len(_SEVEN_VIEWS) + 1
    assert 'id="view-settings"' in html
    assert 'id="drawer-tabs"' in html
    assert html.count("data-tab=") == len(_DRAWER_TABS)
    for tab in _DRAWER_TABS:
        assert f'data-tab="{tab}"' in html
        assert f'id="drawer-panel-{tab}"' in html
    assert 'id="open-settings-btn"' in html
    assert 'id="enroll-model-id"' in html
    assert 'id="btn-enroll-current"' in html
    assert 'id="references-user-body"' in html
    assert 'id="overview-schematic-card"' in html
    assert 'id="lang-switch"' in html
    assert "Model-Genome" in html
    assert (_ROOT / "web" / "i18n.js").is_file()
    assert (_ROOT / "web" / "schematic.js").is_file()


def test_app_js_binds_version_views_and_drawer() -> None:
    script = _read("app.js")
    assert 'apiFetch("/api/version")' in script
    assert '$("app-version").textContent' in script
    assert 'raw.startsWith("v") ? raw : `v${raw}`' in script
    for view_id in _SEVEN_VIEWS:
        assert f'$("{view_id}")' in script
    assert "function setDrawerTab" in script
    for tab in _DRAWER_TABS:
        assert f'name !== "{tab}"' in script
    assert "function enrollCurrentModel" in script
    assert 'apiFetch("/api/references/enroll"' in script
    assert 'fetch("/api/settings/theta"' in script or "settings/theta" in script
    assert "ModelGenomeSchematic" in script or "schematicHooks" in script


def test_served_index_and_version_api() -> None:
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="app-version"' in page.text
    for view_id in _SEVEN_VIEWS:
        assert f'id="{view_id}"' in page.text
    script = client.get("/app.js")
    assert script.status_code == 200
    assert 'apiFetch("/api/version")' in script.text
    version = client.get("/api/version")
    assert version.status_code == 200
    raw = version.json()["version"]
    assert raw == get_version()
    shown = raw if raw.startswith("v") else f"v{raw}"
    assert shown == f"v{get_version()}"


def test_settings_enroll_history_export_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "flow.gguf"
    write_minimal_gguf(model)
    client = TestClient(app)

    settings = client.get("/api/settings/theta")
    assert settings.status_code == 200
    ids = {row["variant_id"] for row in settings.json()["models"]}
    assert {"theta-200M", "theta-1B", "theta-3B"} <= ids

    enrolled = client.post(
        "/api/references/enroll",
        json={"path": str(model), "model_id": "lab/ui-flow", "repo": "lab/repo"},
    )
    assert enrolled.status_code == 200, enrolled.text
    listed = client.get("/api/references")
    assert listed.status_code == 200
    assert any(row["model_id"] == "lab/ui-flow" for row in listed.json()["user"])

    analyzed = client.post("/api/analyze", json={"path": str(model)})
    assert analyzed.status_code == 200, analyzed.text
    body = analyzed.json()
    assert body["dna_lineage"]["primary_match"] == "lab/ui-flow"
    history = client.get("/api/history")
    assert history.status_code == 200
    assert history.json()["entries"][0]["kind"] == "analyze"

    exported = client.post(
        "/api/export/html",
        json={
            "kind": "analyze",
            "payload": {
                **body,
                "notes": ["<script>alert(1)</script>"],
            },
        },
    )
    assert exported.status_code == 200, exported.text
    page = exported.json()["html"]
    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page

    removed = client.delete("/api/references/lab/ui-flow")
    assert removed.status_code == 200, removed.text
