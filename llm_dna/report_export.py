from __future__ import annotations

import html
import json
from datetime import datetime, timezone

from llm_dna.schema.report import InspectionJobResult, ModelCompareResult
from llm_dna.version import __version__

_DARK_CSS = """
body{margin:0;background:#080c14;color:#e2e8f0;font-family:Segoe UI,system-ui,sans-serif;line-height:1.45;}
.wrap{max-width:1100px;margin:0 auto;padding:24px 20px 48px;}
h1{color:#00d4ff;font-size:1.35rem;margin:0 0 4px;}
.meta{color:#94a3b8;font-size:.85rem;margin-bottom:20px;}
.card{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px 16px;margin-bottom:14px;}
pre{white-space:pre-wrap;word-break:break-word;font-size:.78rem;color:#cbd5e1;}
table{width:100%;border-collapse:collapse;font-size:.8rem;}
td,th{border-bottom:1px solid #1e293b;padding:6px 8px;text-align:left;vertical-align:top;}
th{color:#94a3b8;}
"""


def _header(title: str, sha: str = "") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sha_line = f" | SHA-256: {html.escape(sha)}" if sha else ""
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"/><title>{html.escape(title)}</title>
<style>{_DARK_CSS}</style></head><body><div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="meta">Model-Genome v{html.escape(__version__)} | generated {html.escape(ts)}{sha_line}</p>"""


def render_analysis_html(result: InspectionJobResult) -> str:
    sha = str((result.file_guard or {}).get("before_sha256") or "")
    title = "Model-Genome Analysis Report"
    lineage = result.dna_lineage
    primary = html.escape(str(lineage.primary_match or "—"))
    pct = html.escape(str(lineage.primary_pct))
    axes = result.axes
    parts = [
        _header(title, sha),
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
        html.escape(json.dumps(result.model_dump(), ensure_ascii=False, indent=2)),
        "</pre></section></div></body></html>",
    ]
    return "".join(parts)


def render_compare_html(result: ModelCompareResult) -> str:
    title = "Model-Genome Compare Report"
    parts = [
        _header(title),
        '<section class="card"><h2>Compare summary</h2><table>',
        f"<tr><th>A</th><td>{html.escape(result.path_a)}</td></tr>",
        f"<tr><th>B</th><td>{html.escape(result.path_b)}</td></tr>",
        f"<tr><th>Similarity</th><td>{html.escape(str(result.similarity_pct))}%</td></tr>",
        f"<tr><th>Modified tensors</th><td>{html.escape(str(result.modified_tensors))}</td></tr>",
        "</table></section>",
        '<section class="card"><h2>JSON snapshot</h2><pre>',
        html.escape(json.dumps(result.model_dump(), ensure_ascii=False, indent=2)),
        "</pre></section></div></body></html>",
    ]
    return "".join(parts)