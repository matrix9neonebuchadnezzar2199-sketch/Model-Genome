"""Supply-chain UI contract: nine-row table, escaping, HTML export."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.cli import main
from model_genome.report_export import render_analysis_html, render_compare_html
from model_genome.scan.compare import compare_models
from model_genome.scan.pipeline import analyze_path
from model_genome.schema.report import (
    SupplyChainCheck,
    SupplyChainCheckId,
    SupplyChainStatus,
)
from tests.fixtures.gguf_builder import write_minimal_gguf

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = "<script>alert(1)</script>"
_ESCAPED = "&lt;script&gt;alert(1)&lt;/script&gt;"
_HARNESS = Path(__file__).parent / "js" / "supply_chain_harness.js"


def _read_web(name: str) -> str:
    return (_ROOT / "web" / name).read_text(encoding="utf-8")


def test_security_view_has_supply_chain_hosts() -> None:
    html = _read_web("index.html")
    assert 'id="supply-chain-security-card"' in html
    assert 'id="supply-chain-security-host"' in html
    assert html.index("supply-chain-security-card") < html.index("security-findings-host")


def test_app_js_declares_supply_chain_contract() -> None:
    script = _read_web("app.js")
    assert "const SUPPLY_CHAIN_IDS" in script
    assert "normalizeSupplyChainRows" in script
    assert "compareResultBanners" in script
    assert "renderSupplyChainSecurityPanel" in script
    assert "renderSupplyChainIntro" in script
    assert "supplyChainRowReasonText" in script
    assert 'SUPPLY_CHAIN_EVIDENCE_GGUF_METADATA_URL = "gguf:metadata rule=metadata_url"' in script
    assert 'SUPPLY_CHAIN_EVIDENCE_GGUF_METADATA_KEY = "gguf:metadata rule=metadata_key"' in script
    assert "metadata_key=" not in script
    for check_id in ("metadata", "jinja", "baseline"):
        assert f'"{check_id}"' in script


def test_i18n_supply_chain_and_help_keys() -> None:
    i18n = _read_web("i18n.js")
    assert '"supplyChain.hintCompare"' in i18n
    assert '"supplyChain.baselineHint"' in i18n
    assert '"compare.pendingWithPrevious"' in i18n
    assert '"compare.previousResult"' in i18n
    assert '"supplyChain.title": "AI サプライチェーン検査"' in i18n
    assert '"supplyChain.hintSingle": "メタデータと同じフォルダの設定ファイルを静的に検査します。基準との照合には2モデル比較を使います。"' in i18n
    assert '"supplyChain.id.metadata": "モデルのメタデータ"' in i18n
    assert '"supplyChain.id.jinja": "Jinja テンプレートの危険な構文"' in i18n
    assert '"supplyChain.col.reason"' in i18n
    assert '"supplyChain.reason.metadataUrl": "メタデータにURLが含まれています。配布元の紹介など正当な用途でも表示されます。"' in i18n
    assert '"supplyChain.reason.modelfile.absent"' in i18n
    assert '"status.not_compared": "未比較"' in i18n
    assert "metadata_key_unknown" not in i18n
    assert "metadataUrlKey" not in i18n
    assert "1〜8 行はモデル B" in i18n
    assert '"supplyChain.title": "AI supply chain inspection"' in i18n
    assert "配布まわり" not in i18n
    assert "メーカー公式" not in i18n
    assert '"status.flagged"' in i18n


def test_export_html_from_typed_reports_and_api(tmp_path: Path) -> None:
    bad = tmp_path / "bad.gguf"
    write_minimal_gguf(bad, include_chat_template="{% import os %}")
    report = analyze_path(str(bad))
    assert any(row.status == SupplyChainStatus.flagged for row in report.supply_chain)

    page = render_analysis_html(report)
    assert "Supply-chain static safety" in page
    assert "flagged" in page
    assert "<script>" not in page

    xss_row = SupplyChainCheck(
        id=SupplyChainCheckId.jinja,
        status=SupplyChainStatus.flagged,
        evidence=[_SCRIPT],
    )
    patched = report.model_copy(
        update={
            "supply_chain": [
                xss_row if row.id == SupplyChainCheckId.jinja else row for row in report.supply_chain
            ]
        }
    )
    page_xss = render_analysis_html(patched)
    assert _ESCAPED in page_xss
    assert "<script>" not in page_xss

    client = TestClient(app)
    exported = client.post(
        "/api/export/html",
        json={"kind": "analyze", "payload": patched.model_dump(mode="json")},
    )
    assert exported.status_code == 200, exported.text
    api_html = exported.json()["html"]
    assert "flagged" in api_html
    assert _ESCAPED in api_html
    assert "<script>" not in api_html

    left = tmp_path / "left.gguf"
    right = tmp_path / "right.gguf"
    write_minimal_gguf(left, include_chat_template="{{ bos_token }}")
    write_minimal_gguf(right, include_chat_template="{% import os %}")
    compared = compare_models(str(left), str(right))
    assert len(compared.supply_chain) == len(SupplyChainCheckId)
    compare_page = render_compare_html(compared)
    assert "user-selected reference" in compare_page
    assert any(
        row.status in (SupplyChainStatus.changed, SupplyChainStatus.match, SupplyChainStatus.flagged)
        for row in compared.supply_chain
    )
    cmp_export = client.post(
        "/api/export/html",
        json={"kind": "compare", "payload": compared.model_dump(mode="json")},
    )
    assert cmp_export.status_code == 200, cmp_export.text
    assert "Supply-chain static safety" in cmp_export.json()["html"]


def test_cli_analyze_html_preserves_supply_chain_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "cli_sc.gguf"
    write_minimal_gguf(model, include_chat_template="{% import os %}")
    out_html = tmp_path / "report.html"
    monkeypatch.setattr(
        sys,
        "argv",
        ["model-genome", "--analyze", str(model), "--out-html", str(out_html)],
    )
    main()
    page = out_html.read_text(encoding="utf-8")
    assert "Supply-chain static safety" in page
    assert "flagged" in page
    assert "<script>" not in page


def test_empty_supply_chain_list_renders_nine_unavailable(tmp_path: Path) -> None:
    model = tmp_path / "plain.gguf"
    write_minimal_gguf(model)
    report = analyze_path(str(model)).model_copy(update={"supply_chain": []})
    page = render_analysis_html(report)
    assert page.count("unavailable") >= 9


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_supply_chain_ui_node_harness() -> None:
    proc = subprocess.run(
        ["node", str(_HARNESS)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("ok ") == 12


def test_supply_chain_table_pill_nowrap_in_css() -> None:
    css = _read_web("styles.css")
    assert ".supply-chain-table .sec-pill { white-space: nowrap; }" in css