from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from model_genome.schema.report import InspectionJobResult, ModelCompareResult
from model_genome.version import __version__

_DARK_CSS = """
body{margin:0;background:#080c14;color:#e2e8f0;font-family:Segoe UI,system-ui,sans-serif;line-height:1.45;}
.wrap{max-width:1100px;margin:0 auto;padding:24px 20px 48px;}
h1{color:#00d4ff;font-size:1.35rem;margin:0 0 4px;}
.meta{color:#94a3b8;font-size:.85rem;margin-bottom:20px;}
.card{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px 16px;margin-bottom:14px;}
pre{white-space:pre-wrap;word-break:break-word;font-size:.78rem;color:#cbd5e1;}
table{width:100%;border-collapse:collapse;font-size:.80rem;}
td,th{border-bottom:1px solid #1e293b;padding:6px 8px;text-align:left;vertical-align:top;}
th{color:#94a3b8;}
.supply-chain-evidence{margin:0;padding-left:1.1rem;}
"""

_SUPPLY_CHAIN_IDS = (
    "metadata",
    "jinja",
    "hidden",
    "system",
    "download_exec",
    "forced_tool",
    "agent",
    "modelfile",
    "baseline",
)

_SCOPE_AREA_LABELS = {
    "file_format": "File format",
    "pickle_zip": "Pickle / ZIP members",
    "gguf_header": "GGUF header",
    "gguf_shards": "GGUF shards",
    "safetensors_header": "Safetensors header",
    "tensor_sample": "Tensor sample fingerprints",
    "security_five": "Security five categories",
    "jinja": "Jinja template",
    "jinja_ast": "Jinja AST",
    "jinja_regex_fallback": "Jinja regex fallback",
    "sidecar": "Sidecar files",
    "modelfile": "Modelfile",
    "tokenizer_config": "tokenizer_config.json",
    "supply_chain_nine": "Supply chain nine rows",
}

_SCOPE_BLIND = {
    "pickle_zip": "Encrypted ZIP; members beyond cap",
    "tensor_sample": "Unsampled tensors",
    "safetensors_header": "Tensor payload bytes not read",
}


def _format_scope_progress(checked: int, total: int | None, unit: str) -> str:
    if total is None:
        return str(checked) if checked > 0 else "—"
    suffix = f" {unit}" if unit else ""
    return f"{checked}/{total}{suffix}"


def _render_inspection_scope_section(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return (
            '<section class="card"><h2>Inspection scope</h2>'
            '<p class="meta">No inspection_scope rows recorded (treated as not checked).</p></section>'
        )
    body_parts: list[str] = []
    for row in rows:
        area = str(row.get("area", ""))
        label = _SCOPE_AREA_LABELS.get(area, area)
        state = html.escape(str(row.get("state", "not_checked")))
        progress = html.escape(_format_scope_progress(int(row.get("checked") or 0), row.get("total"), str(row.get("unit") or "")))
        reasons_raw = row.get("reasons") or []
        reasons_items = "".join(f'<li class="mono">{html.escape(str(item))}</li>' for item in reasons_raw if item)
        reasons_html = f'<ul class="supply-chain-evidence">{reasons_items}</ul>' if reasons_items else "—"
        blind = _SCOPE_BLIND.get(area, "")
        blind_html = html.escape(blind) if blind else "—"
        body_parts.append(
            f"<tr><th scope=\"row\">{html.escape(label)}</th><td>{state}</td>"
            f"<td class=\"mono\">{progress}</td><td>{reasons_html}</td><td>{blind_html}</td></tr>"
        )
    return (
        '<section class="card"><h2>Inspection scope</h2>'
        '<p class="meta">Independent of detections. Offline synthetic benchmark only; real-world precision unknown.</p>'
        "<table><thead><tr><th>Area</th><th>State</th><th>Progress</th><th>Reasons</th><th>Blind spots</th></tr></thead>"
        f"<tbody>{''.join(body_parts)}</tbody></table></section>"
    )


def _normalize_scope_rows(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    rows: list[dict[str, Any]] = []
    for row in raw:
        if isinstance(row, BaseModel):
            row = row.model_dump(mode="json")
        if not isinstance(row, dict):
            continue
        area = row.get("area")
        if not isinstance(area, str) or not area:
            continue
        reasons_raw = row.get("reasons")
        reasons = [str(item) for item in reasons_raw] if isinstance(reasons_raw, list) else []
        rows.append(
            {
                "area": area,
                "state": str(row.get("state") or "not_checked"),
                "checked": int(row.get("checked") or 0),
                "total": row.get("total"),
                "unit": str(row.get("unit") or ""),
                "reasons": reasons,
            }
        )
    return rows


def _render_theta_sampling_section(theta: Any) -> str:
    if theta is None:
        return ""
    if isinstance(theta, BaseModel):
        theta = theta.model_dump(mode="json")
    if not isinstance(theta, dict):
        return ""
    sampling = theta.get("sampling")
    if not isinstance(sampling, dict) or not sampling:
        return (
            '<section class="card"><h2>Theta sampling</h2>'
            '<p class="meta">No sampling record (legacy or Theta not run).</p></section>'
        )
    limits = sampling.get("limits") if isinstance(sampling.get("limits"), dict) else {}
    max_bytes = limits.get("max_bytes")
    max_tensors = limits.get("max_tensors")
    missing_raw = sampling.get("missing")
    missing = [html.escape(str(item)) for item in missing_raw] if isinstance(missing_raw, list) else []
    missing_html = ", ".join(missing) if missing else "—"
    return (
        '<section class="card"><h2>Theta sampling</h2>'
        '<p class="meta">Byte/tensor counts within caps—not an accuracy guarantee.</p>'
        "<table><tbody>"
        f"<tr><th>Tensors sampled</th><td>{html.escape(str(sampling.get('sampled_tensors', '—')))}"
        f" / {html.escape(str(sampling.get('total_tensors', '—')))}</td></tr>"
        f"<tr><th>Bytes read</th><td>{html.escape(str(sampling.get('sampled_bytes', '—')))}"
        f" / {html.escape(str(max_bytes if max_bytes is not None else '—'))}</td></tr>"
        f"<tr><th>Limits</th><td>max_tensors={html.escape(str(max_tensors if max_tensors is not None else '—'))}</td></tr>"
        f"<tr><th>Missing tensors</th><td>{missing_html}</td></tr>"
        "</tbody></table></section>"
    )


def _render_weight_comparison_section(wc: Any) -> str:
    if isinstance(wc, BaseModel):
        wc = wc.model_dump(mode="json")
    if not isinstance(wc, dict):
        wc = {}
    mean = wc.get("mean_cosine")
    mean_text = "—" if mean is None else html.escape(str(mean))
    reasons_raw = wc.get("reasons")
    reasons = [str(item) for item in reasons_raw] if isinstance(reasons_raw, list) else []
    reasons_items = "".join(f'<li class="mono">{html.escape(item)}</li>' for item in reasons)
    reasons_html = f'<ul class="supply-chain-evidence">{reasons_items}</ul>' if reasons_items else "—"
    cross = bool(wc.get("cross_quantization"))
    return (
        '<section class="card"><h2>Weight sample comparison</h2>'
        '<p class="meta">Numeric dequant prefix sample—not tampering proof. '
        "Cross-quantization alone is not tampering.</p>"
        "<table><tbody>"
        f"<tr><th>State</th><td>{html.escape(str(wc.get('state', 'not_checked')))}</td></tr>"
        f"<tr><th>Sampled / eligible</th><td>{html.escape(str(wc.get('sampled_tensors', 0)))}"
        f" / {html.escape(str(wc.get('eligible_tensors', 0)))} tensors</td></tr>"
        f"<tr><th>Mean cosine</th><td class=\"mono\">{mean_text}</td></tr>"
        f"<tr><th>Cross-quantization</th><td>{html.escape('yes' if cross else 'no')}</td></tr>"
        f"<tr><th>Reasons</th><td>{reasons_html}</td></tr>"
        "</tbody></table></section>"
    )


_SUPPLY_CHAIN_LABELS = {
    "metadata": "GGUF metadata",
    "jinja": "Dangerous Jinja",
    "hidden": "Hidden instructions",
    "system": "Fabricated system messages",
    "download_exec": "Download / execution directives",
    "forced_tool": "Forced tool call",
    "agent": "Agent manipulation",
    "modelfile": "Ollama Modelfile",
    "baseline": "Baseline template compare",
}


def _header(title: str, sha: str = "") -> str:
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    sha_line = f" | SHA-256: {html.escape(sha)}" if sha else ""
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"/><title>{html.escape(title)}</title>
<style>{_DARK_CSS}</style></head><body><div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="meta">Model-Genome v{html.escape(__version__)} | generated {html.escape(ts)}{sha_line}</p>"""


def _normalize_supply_chain(raw: Any) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(raw, list):
        for row in raw:
            if isinstance(row, BaseModel):
                row = row.model_dump(mode="json")
            if not isinstance(row, dict):
                continue
            row_id = row.get("id")
            if isinstance(row_id, str):
                id_text = row_id
            else:
                id_text = str(row_id) if row_id is not None else ""
            if id_text not in _SUPPLY_CHAIN_IDS:
                continue
            evidence_raw = row.get("evidence")
            evidence = [str(item) for item in evidence_raw] if isinstance(evidence_raw, list) else []
            status = row.get("status")
            if isinstance(status, str):
                status_text = status
            elif status is not None and hasattr(status, "value"):
                status_text = str(status.value)
            else:
                status_text = str(status) if status else "unavailable"
            if not status_text:
                status_text = "unavailable"
            by_id[id_text] = {"id": id_text, "status": status_text, "evidence": evidence}
    return [by_id.get(row_id, {"id": row_id, "status": "unavailable", "evidence": []}) for row_id in _SUPPLY_CHAIN_IDS]


def _supply_chain_rows(result: InspectionJobResult | ModelCompareResult) -> list[dict[str, Any]]:
    return _normalize_supply_chain(result.supply_chain)


def _render_supply_chain_section(
    rows: list[dict[str, Any]],
    *,
    caption: str,
) -> str:
    body_parts: list[str] = []
    for row in rows:
        evidence_items = "".join(
            f"<li class=\"mono\">{html.escape(str(item))}</li>" for item in row.get("evidence") or []
        )
        evidence_html = (
            f"<ul class=\"supply-chain-evidence\">{evidence_items}</ul>"
            if evidence_items
            else "—"
        )
        label = _SUPPLY_CHAIN_LABELS.get(str(row.get("id", "")), str(row.get("id", "")))
        status = html.escape(str(row.get("status", "unavailable")))
        body_parts.append(
            f"<tr><th scope=\"row\">{html.escape(label)}</th>"
            f"<td>{status}</td><td>{evidence_html}</td></tr>"
        )
    return (
        '<section class="card"><h2>Supply-chain static safety</h2>'
        f'<p class="meta">{html.escape(caption)}</p>'
        "<table><thead><tr><th>Check</th><th>Status</th><th>Evidence</th></tr></thead>"
        f"<tbody>{''.join(body_parts)}</tbody></table></section>"
    )


def render_analysis_html(result: InspectionJobResult) -> str:
    sha = str((result.file_guard or {}).get("before_sha256") or "")
    title = "Model-Genome Analysis Report"
    lineage = result.dna_lineage
    primary = html.escape(str(lineage.primary_match or "—"))
    pct = html.escape(str(lineage.primary_pct))
    axes = result.axes
    supply_rows = _supply_chain_rows(result)
    supply_section = _render_supply_chain_section(
        supply_rows,
        caption="Single-file static checks. Baseline row compares enrolled templates.",
    )
    scope_section = _render_inspection_scope_section(_normalize_scope_rows(result.inspection_scope))
    theta_section = _render_theta_sampling_section(result.theta)
    parts = [
        _header(title, sha),
        supply_section,
        scope_section,
        theta_section,
        '<section class="card"><h2>Summary</h2><table>',
        f"<tr><th>Primary DNA</th><td>{primary} ({pct}%)</td></tr>",
        f"<tr><th>Coverage</th><td>{html.escape(str(axes.coverage.value))}</td></tr>",
        f"<tr><th>Security</th><td>{html.escape(str(axes.security_assessment.value))}</td></tr>",
        f"<tr><th>Patch</th><td>{html.escape(str(axes.patch_findings.value))}</td></tr>",
        "</table></section>",
        '<section class="card"><h2>Notes</h2><pre>',
        html.escape("\n".join(result.notes or [])),
        "</pre></section>",
        '<section class="card"><h2>JSON snapshot</h2><pre>',
        html.escape(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)),
        "</pre></section></div></body></html>",
    ]
    return "".join(parts)


def render_compare_html(result: ModelCompareResult) -> str:
    title = "Model-Genome Compare Report"
    supply_rows = _supply_chain_rows(result)
    supply_section = _render_supply_chain_section(
        supply_rows,
        caption="A is the user-selected reference; B is the comparison target (not labeled official).",
    )
    weight_section = _render_weight_comparison_section(result.weight_comparison)
    parts = [
        _header(title),
        supply_section,
        weight_section,
        '<section class="card"><h2>Compare summary</h2><table>',
        f"<tr><th>A</th><td>{html.escape(result.path_a)}</td></tr>",
        f"<tr><th>B</th><td>{html.escape(result.path_b)}</td></tr>",
        f"<tr><th>Similarity</th><td>{html.escape(str(result.similarity_pct))}%</td></tr>",
        f"<tr><th>Modified tensors</th><td>{html.escape(str(result.modified_tensors))}</td></tr>",
        "</table></section>",
        '<section class="card"><h2>JSON snapshot</h2><pre>',
        html.escape(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)),
        "</pre></section></div></body></html>",
    ]
    return "".join(parts)