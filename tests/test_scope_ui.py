"""Phase 14/16 presentation: inspection_scope, weight_comparison, theta sampling UI + HTML export."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.report_export import render_analysis_html, render_compare_html
from model_genome.scan.compare import compare_models
from model_genome.scan.pipeline import analyze_path
from model_genome.schema.report import InspectionScopeArea, ThetaPanel
from tests.fixtures.gguf_builder import write_minimal_gguf

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = "<script>alert(1)</script>"
_ESCAPED = "&lt;script&gt;alert(1)&lt;/script&gt;"
_HARNESS = Path(__file__).parent / "js" / "scope_harness.js"


def _read_web(name: str) -> str:
    return (_ROOT / "web" / name).read_text(encoding="utf-8")


def test_security_view_has_inspection_scope_hosts() -> None:
    html = _read_web("index.html")
    assert 'id="inspection-scope-security-card"' in html
    assert 'id="inspection-scope-security-host"' in html
    assert html.index("inspection-scope-security-card") < html.index("security-findings-host")


def test_app_js_declares_scope_contract() -> None:
    script = _read_web("app.js")
    assert "INSPECTION_SCOPE_AREA_ORDER" in script
    assert "normalizeInspectionScopeRows" in script
    assert "renderWeightComparisonBlock" in script
    assert "formatThetaSamplingLine" in script
    for area in ("pickle_zip", "tensor_sample", "jinja"):
        assert f'"{area}"' in script


def test_i18n_scope_weight_theta_keys() -> None:
    i18n = _read_web("i18n.js")
    assert '"inspectionScope.title": "検査範囲（見た／見ていない）"' in i18n
    assert '"inspectionScope.benchmarkNote"' in i18n
    assert '"weightComparison.noteCrossQuant"' in i18n
    assert '"theta.samplingNote"' in i18n
    assert '"inspectionScope.title": "Inspection scope (checked / not checked)"' in i18n
    assert "reliability percent" in i18n or "信頼度％" in i18n
    assert '"inspectionScope.col.blind": "検査の限界"' in i18n
    assert '"inspectionScope.progressUnknown": "不明"' in i18n
    assert "盲角" not in i18n


def test_backend_scope_areas_and_units_have_jp_labels(tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    write_minimal_gguf(model)
    report = analyze_path(str(model))
    assert report.inspection_scope
    i18n = _read_web("i18n.js")
    for row in report.inspection_scope:
        assert f'"inspectionScope.area.{row.area}":' in i18n, row.area
        if row.unit:
            assert f'"inspectionScope.unit.{row.unit}":' in i18n, row.unit


def test_export_html_scope_weight_theta_and_api(tmp_path: Path) -> None:
    model = tmp_path / "scope.gguf"
    write_minimal_gguf(model, include_chat_template="{% import os %}")
    report = analyze_path(str(model))
    assert report.inspection_scope

    xss_scope = InspectionScopeArea(
        area="pickle_zip",
        state="partial",
        checked=1,
        total=2,
        unit="zip_member",
        reasons=[_SCRIPT],
    )
    patched = report.model_copy(
        update={
            "inspection_scope": [xss_scope, *[row for row in report.inspection_scope if row.area != "pickle_zip"]],
            "theta": ThetaPanel(
                status="ready",
                sampling={
                    "sampled_tensors": 2,
                    "sampled_bytes": 4096,
                    "total_tensors": 10,
                    "limits": {"max_tensors": 64, "max_bytes": 67108864},
                    "missing": [],
                },
            ),
        }
    )
    page = render_analysis_html(patched)
    assert "Inspection scope" in page
    assert "pickle_zip" not in page or "Pickle" in page
    assert _ESCAPED in page
    assert "<script>" not in page
    assert "Theta sampling" in page
    assert "4096" in page

    left = tmp_path / "left.gguf"
    right = tmp_path / "right.gguf"
    write_minimal_gguf(left)
    write_minimal_gguf(right)
    compared = compare_models(str(left), str(right))
    compare_page = render_compare_html(compared)
    assert "Weight sample comparison" in compare_page
    assert "eligible" in compare_page.lower()

    client = TestClient(app)
    exported = client.post(
        "/api/export/html",
        json={"kind": "analyze", "payload": patched.model_dump(mode="json")},
    )
    assert exported.status_code == 200, exported.text
    api_html = exported.json()["html"]
    assert "Inspection scope" in api_html
    assert "Theta sampling" in api_html
    assert _ESCAPED in api_html

    cmp_export = client.post(
        "/api/export/html",
        json={"kind": "compare", "payload": compared.model_dump(mode="json")},
    )
    assert cmp_export.status_code == 200, cmp_export.text
    assert "Weight sample comparison" in cmp_export.json()["html"]


def test_old_history_without_scope_fields_export(tmp_path: Path) -> None:
    model = tmp_path / "old.gguf"
    write_minimal_gguf(model)
    report = analyze_path(str(model))
    legacy = report.model_dump(mode="json")
    legacy.pop("inspection_scope", None)
    if legacy.get("theta"):
        legacy["theta"].pop("sampling", None)
    page = render_analysis_html(type(report).model_validate(legacy))
    assert "No inspection_scope rows" in page or "Inspection scope" in page

    compared = compare_models(str(model), str(model))
    cmp_payload = compared.model_dump(mode="json")
    cmp_payload.pop("weight_comparison", None)
    cmp_page = render_compare_html(type(compared).model_validate(cmp_payload))
    assert "Weight sample comparison" in cmp_page


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_scope_ui_node_harness() -> None:
    proc = subprocess.run(
        ["node", str(_HARNESS)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("ok ") == 7