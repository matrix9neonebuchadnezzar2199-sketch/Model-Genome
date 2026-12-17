function apiFetch(url, options) {
  const opts = options ? { ...options } : {};
  opts.headers = { ...(options && options.headers), "X-Model-Genome-Request": "1" };
  return fetch(url, opts);
}

function t(key, vars) {
  return window.ModelGenomeI18n ? window.ModelGenomeI18n.t(key, vars) : key;
}

function viewLabel(index) {
  return window.ModelGenomeI18n ? window.ModelGenomeI18n.viewLabel(index) : String(index);
}

let settingsOpen = false;
let thetaSettingsCache = null;
let thetaDownloadJobId = null;
let thetaDownloadPoll = null;
// 前回の GET が返る前に次の tick が来ても、要求を重ねない。
let thetaDownloadPollBusy = false;

const BLOCK_IDS = ["embed", "ple", "blocks", "norm", "head"];

const BLOCK_DEFS = [
  { id: "embed", label: "トークン埋め込み", category: "embedding" },
  { id: "ple", label: "N-gram / PLE", category: "embedding" },
  { id: "blocks", label: "ハイブリッド / Transformer ブロック群", category: "backbone" },
  { id: "norm", label: "最終正規化", category: "norm" },
  { id: "head", label: "LM ヘッド", category: "head" },
];

const GENRES = [
  "日本語・和文",
  "コード・構文",
  "数学・論理",
  "英語・知識",
  "拒否・安全定型",
  "汎用・構造",
];

const GENRE_COLORS = {
  "日本語・和文": "#00d4ff",
  "コード・構文": "#8b5cf6",
  "数学・論理": "#34d399",
  "英語・知識": "#38bdf8",
  "拒否・安全定型": "#f59e0b",
  "汎用・構造": "#64748b",
};

const EXPERT_MODES = ["genre", "index", "heat", "impact"];

const AXIS_ORDER = [
  ["coverage", "axis.coverage"],
  ["security_assessment", "axis.security"],
  ["lineage_identification", "axis.lineage"],
  ["patch_findings", "axis.patch"],
  ["capability", "axis.capability"],
];

const METHOD_LABELS = {
  tensor_blake2b: "blake2b一致",
  quant_structure: "構造・量子化類似",
  theta_cosine: "Theta 128D近傍",
};

const STATUS_LABEL = {
  detected: "検出",
  warning: "警告",
  clean: "正常",
  not_applicable: "N/A",
  modified: "改変",
  matched: "一致",
  unverified: "未検証",
};

const PILL_CLASS = [
  "detected",
  "warning",
  "clean",
  "not_applicable",
  "modified",
  "matched",
  "unverified",
  "clear",
  "flagged",
  "partial",
  "complete",
  "not_checked",
  "not_compared",
  "unavailable",
  "error",
  "changed",
  "match",
];

// === supply-chain-ui (tests/js/supply_chain_harness.js) ===
const SUPPLY_CHAIN_IDS = [
  "metadata",
  "jinja",
  "hidden",
  "system",
  "download_exec",
  "forced_tool",
  "agent",
  "modelfile",
  "baseline",
];

const SUPPLY_CHAIN_REVIEW_STATUSES = ["flagged", "partial", "error", "changed"];

const SUPPLY_CHAIN_EVIDENCE_GGUF_METADATA_URL = "gguf:metadata rule=metadata_url";
const SUPPLY_CHAIN_EVIDENCE_GGUF_METADATA_KEY = "gguf:metadata rule=metadata_key";
const SUPPLY_CHAIN_EVIDENCE_SAFETENSORS_METADATA_KEY = "safetensors:metadata rule=metadata_key";

function normalizeSupplyChainRows(raw) {
  const byId = new Map();
  (Array.isArray(raw) ? raw : []).forEach((row) => {
    if (!row || typeof row.id !== "string" || !SUPPLY_CHAIN_IDS.includes(row.id)) return;
    const evidence = Array.isArray(row.evidence) ? row.evidence.map((item) => String(item ?? "")) : [];
    const status = typeof row.status === "string" && row.status ? row.status : "unavailable";
    byId.set(row.id, { id: row.id, status, evidence });
  });
  return SUPPLY_CHAIN_IDS.map((id) => byId.get(id) || { id, status: "unavailable", evidence: [] });
}

function supplyChainReviewCount(rows) {
  return rows.filter((row) => SUPPLY_CHAIN_REVIEW_STATUSES.includes(row.status)).length;
}

function supplyChainIsIncomplete(rows) {
  return rows.some((row) => row.status === "unavailable" || row.status === "partial" || row.status === "error");
}

function supplyChainNeedsReview(rows) {
  return supplyChainReviewCount(rows) > 0;
}

function supplyChainSummaryText(rows, hasSource) {
  if (!hasSource) return t("supplyChain.summaryEmpty");
  const review = supplyChainReviewCount(rows);
  if (review) return t("supplyChain.summaryReview", { n: review });
  if (supplyChainIsIncomplete(rows)) return t("supplyChain.headlineIncomplete");
  return t("supplyChain.summaryClear");
}

function supplyChainEvidenceFlags(evidence) {
  let legacyMetadataRisk = false;
  let ggufMetadataUrl = false;
  let ggufMetadataKey = false;
  let safetensorsMetadataKey = false;
  (evidence || []).forEach((item) => {
    const text = String(item ?? "").trim();
    if (text === SUPPLY_CHAIN_EVIDENCE_GGUF_METADATA_URL) ggufMetadataUrl = true;
    if (text === SUPPLY_CHAIN_EVIDENCE_GGUF_METADATA_KEY) ggufMetadataKey = true;
    if (text === SUPPLY_CHAIN_EVIDENCE_SAFETENSORS_METADATA_KEY) safetensorsMetadataKey = true;
    if (/\bmetadata_risk\b/.test(text)) legacyMetadataRisk = true;
  });
  return { legacyMetadataRisk, ggufMetadataUrl, ggufMetadataKey, safetensorsMetadataKey };
}

function supplyChainModelfileAbsent(evidence) {
  return (evidence || []).some((item) => String(item).includes("Modelfile status=absent"));
}

function supplyChainRowEffectiveStatus(row, mode) {
  if (row.id === "baseline" && mode === "single" && row.status === "unavailable") {
    return "not_compared";
  }
  return row.status;
}

function supplyChainRowReasonText(row, mode) {
  const status = supplyChainRowEffectiveStatus(row, mode);
  const evidence = row.evidence || [];
  if (row.id === "modelfile" && row.status === "not_applicable" && supplyChainModelfileAbsent(evidence)) {
    return t("supplyChain.reason.modelfile.absent");
  }
  if (row.id === "metadata") {
    const flags = supplyChainEvidenceFlags(evidence);
    if (flags.legacyMetadataRisk) return t("supplyChain.legacyMetadataReason");
    if (status === "flagged" || status === "partial") {
      const parts = [];
      if (flags.ggufMetadataUrl) parts.push(t("supplyChain.reason.metadataUrl"));
      if (flags.ggufMetadataKey || flags.safetensorsMetadataKey) parts.push(t("supplyChain.reason.metadataKey"));
      if (parts.length) return parts.join(" ");
    }
  }
  const key = `supplyChain.reason.${row.id}.${status}`;
  let text = t(key);
  if (text === key) {
    const generic = `supplyChain.reason._any.${status}`;
    text = t(generic);
    if (text === generic) text = "";
  }
  return text;
}

function supplyChainRowRemediationText(row, mode) {
  const evidence = row.evidence || [];
  if (row.id === "modelfile" && row.status === "not_applicable" && supplyChainModelfileAbsent(evidence)) {
    return t("supplyChain.remediation.modelfile.absent");
  }
  if (row.id === "metadata" && supplyChainEvidenceFlags(evidence).legacyMetadataRisk) {
    return t("supplyChain.remediation.reinspect");
  }
  const status = supplyChainRowEffectiveStatus(row, mode);
  const key = `supplyChain.remediation.${row.id}.${status}`;
  let text = t(key);
  if (text === key) {
    const generic = `supplyChain.remediation._any.${status}`;
    text = t(generic);
    if (text === generic) text = "";
  }
  return text;
}

function supplyChainJudgmentHtml(text, row) {
  const trimmed = String(text ?? "").trim();
  if (!trimmed) return `<span class="muted">—</span>`;
  const tone =
    row.status === "flagged" || row.status === "error"
      ? "supply-chain-guidance-warn"
      : row.status === "partial" || row.status === "changed"
        ? "supply-chain-guidance-caution"
        : "supply-chain-guidance-neutral";
  return `<p class="supply-chain-guidance ${tone}">${escHtml(trimmed)}</p>`;
}

function renderSupplyChainIntro(rows, hasSource) {
  if (!hasSource) {
    return `<div class="supply-chain-intro notice" role="note"><p>${escHtml(t("supplyChain.introEmpty"))}</p></div>`;
  }
  let situation = "supplyChain.introClear";
  if (supplyChainReviewCount(rows)) situation = "supplyChain.introReview";
  else if (supplyChainIsIncomplete(rows)) situation = "supplyChain.introIncomplete";
  return `<div class="supply-chain-intro notice" role="note">
      <p>${escHtml(t("supplyChain.introLead"))}</p>
      <p>${escHtml(t(situation))}</p>
      <p class="muted small">${escHtml(t("supplyChain.introDisclaimer"))}</p>
    </div>`;
}

function supplyChainEvidenceHtml(evidence) {
  const items = (evidence || []).map((item) => String(item ?? "").trim()).filter(Boolean);
  if (!items.length) return `<span class="muted">—</span>`;
  const list = `<ul class="supply-chain-evidence">${items.map((item) => `<li class="mono">${escHtml(item)}</li>`).join("")}</ul>`;
  return `<details class="supply-chain-evidence-fold">
    <summary>${escHtml(t("supplyChain.evidenceSummary", { n: items.length }))}</summary>
    ${list}
  </details>`;
}

function supplyChainRowLabel(id) {
  const key = `supplyChain.id.${id}`;
  const label = t(key);
  return label !== key ? label : id;
}

function renderSupplyChainTable(rows, mode, options) {
  const opts = options || {};
  const caption =
    opts.empty && mode === "single"
      ? `<caption class="sr-only">${escHtml(t("supplyChain.tableCaption"))}</caption>`
      : `<caption class="supply-chain-caption">${escHtml(
          mode === "compare" ? t("supplyChain.hintCompare") : t("supplyChain.hintSingle"),
        )}</caption>`;
  const body = rows
    .map((row) => {
      const hint =
        row.id === "baseline" && mode === "single"
          ? `<div class="supply-chain-row-hint muted small">${escHtml(t("supplyChain.baselineHint"))}</div>`
          : "";
      const displayStatus = supplyChainRowEffectiveStatus(row, mode);
      return `<tr>
        <th scope="row">${escHtml(supplyChainRowLabel(row.id))}${hint}</th>
        <td><span class="sec-pill ${pillClass(displayStatus)}">${escHtml(statusLabel(displayStatus))}</span></td>
        <td>${supplyChainJudgmentHtml(supplyChainRowReasonText(row, mode), row)}</td>
        <td>${supplyChainJudgmentHtml(supplyChainRowRemediationText(row, mode), row)}</td>
        <td>${supplyChainEvidenceHtml(row.evidence)}</td>
      </tr>`;
    })
    .join("");
  const emptyNote =
    opts.empty && mode === "single"
      ? `<p class="muted supply-chain-empty" role="status">${escHtml(t("supplyChain.empty"))}</p>`
      : "";
  return `${emptyNote}<table class="dna-table supply-chain-table" aria-describedby="${mode === "compare" ? "supply-chain-compare-title" : "supply-chain-security-title"}">
    ${caption}
    <thead><tr>
      <th scope="col">${escHtml(t("supplyChain.col.check"))}</th>
      <th scope="col">${escHtml(t("supplyChain.col.status"))}</th>
      <th scope="col">${escHtml(t("supplyChain.col.reason"))}</th>
      <th scope="col">${escHtml(t("supplyChain.col.remediation"))}</th>
      <th scope="col">${escHtml(t("supplyChain.col.evidence"))}</th>
    </tr></thead>
    <tbody>${body}</tbody>
  </table>`;
}

function renderSupplyChainSecurityPanel() {
  const card = $("supply-chain-security-card");
  const hasReport = Boolean(lastReport);
  const rows = normalizeSupplyChainRows(hasReport ? lastReport.supply_chain : null);
  const summary = $("supply-chain-security-summary");
  if (summary) summary.textContent = supplyChainSummaryText(rows, hasReport);
  const hint = $("supply-chain-security-hint");
  if (hint) hint.textContent = t("supplyChain.hintSingle");
  if (card) card.setAttribute("aria-busy", requestBusy && hasReport ? "true" : "false");
  const host = $("supply-chain-security-host");
  if (!host) return;
  host.innerHTML =
    renderSupplyChainIntro(rows, hasReport) + renderSupplyChainTable(rows, "single", { empty: !hasReport });
}

function renderSupplyChainCompareBlock(result) {
  const rows = normalizeSupplyChainRows(result?.supply_chain);
  return `<section class="card supply-chain-card supply-chain-compare" aria-labelledby="supply-chain-compare-title">
      <div class="card-row">
        <h3 id="supply-chain-compare-title">${escHtml(t("supplyChain.title"))}</h3>
        <span class="muted">${escHtml(supplyChainSummaryText(rows, true))}</span>
      </div>
      <p class="muted supply-chain-hint">${escHtml(t("supplyChain.hintCompare"))}</p>
      <div class="table-wrap">${renderSupplyChainIntro(rows, true)}${renderSupplyChainTable(rows, "compare", { empty: false })}</div>
    </section>`;
}
// === end supply-chain-ui ===

// === scope-ui (tests/js/scope_harness.js) ===
const INSPECTION_SCOPE_AREA_ORDER = [
  "file_format",
  "pickle_zip",
  "gguf_header",
  "gguf_shards",
  "safetensors_header",
  "tensor_sample",
  "security_five",
  "jinja",
  "jinja_ast",
  "jinja_regex_fallback",
  "sidecar",
  "modelfile",
  "tokenizer_config",
  "supply_chain_nine",
];

function normalizeInspectionScopeRow(raw) {
  if (!raw || typeof raw.area !== "string" || !raw.area) return null;
  const reasons = Array.isArray(raw.reasons) ? raw.reasons.map((item) => String(item ?? "")).filter(Boolean) : [];
  const state = typeof raw.state === "string" && raw.state ? raw.state : "not_checked";
  const checked = Number.isFinite(Number(raw.checked)) ? Math.max(0, Number(raw.checked)) : 0;
  let total = null;
  if (raw.total != null && Number.isFinite(Number(raw.total))) {
    total = Math.max(0, Number(raw.total));
  }
  const unit = typeof raw.unit === "string" ? raw.unit : "";
  return { area: raw.area, state, checked, total, unit, reasons };
}

function normalizeInspectionScopeRows(raw, options) {
  const opts = options || {};
  const legacy = opts.fieldPresent === false;
  const byArea = new Map();
  (Array.isArray(raw) ? raw : []).forEach((row) => {
    const norm = normalizeInspectionScopeRow(row);
    if (norm) byArea.set(norm.area, norm);
  });
  const ordered = [];
  INSPECTION_SCOPE_AREA_ORDER.forEach((area) => {
    if (byArea.has(area)) {
      ordered.push(byArea.get(area));
      byArea.delete(area);
    }
  });
  byArea.forEach((row) => ordered.push(row));
  return { rows: ordered, legacy };
}

function inspectionScopeMetaFromReport(report) {
  if (!report) {
    return { rows: [], legacy: false, fieldPresent: false, hasSource: false };
  }
  const fieldPresent = Object.prototype.hasOwnProperty.call(report, "inspection_scope");
  const bundle = normalizeInspectionScopeRows(report.inspection_scope, { fieldPresent });
  return { ...bundle, fieldPresent, hasSource: true };
}

function inspectionScopeCoverageIncomplete(row) {
  if (row.state === "not_applicable") return false;
  if (row.total == null) return false;
  return row.checked < row.total;
}

function inspectionScopeDisplayState(row) {
  if (row.state === "not_applicable") return row.state;
  if (row.state === "partial" || row.state === "not_checked") return row.state;
  if (inspectionScopeCoverageIncomplete(row)) return "partial";
  return row.state;
}

function inspectionScopeIsIncomplete(meta, rows) {
  if (!meta?.hasSource) return false;
  if (meta.legacy) return true;
  if (meta.fieldPresent && !rows.length) return true;
  return rows.some((row) => {
    if (row.state === "not_applicable") return false;
    if (row.state === "partial" || row.state === "not_checked") return true;
    return inspectionScopeCoverageIncomplete(row);
  });
}

function inspectionScopeAreaLabel(area) {
  const key = `inspectionScope.area.${area}`;
  const label = t(key);
  return label !== key ? label : area;
}

function inspectionScopeBlindSpot(area) {
  const key = `inspectionScope.blind.${area}`;
  const text = t(key);
  return text !== key ? text : "";
}

function inspectionScopeUnitLabel(unit) {
  if (!unit) return "";
  const key = `inspectionScope.unit.${unit}`;
  const label = t(key);
  return label !== key ? label : unit;
}

function formatInspectionScopeProgress(row) {
  const unit = inspectionScopeUnitLabel(row.unit);
  const unitSuffix = unit ? ` ${unit}` : "";
  const checked = Number.isFinite(Number(row.checked)) ? Number(row.checked) : 0;
  if (row.total == null) {
    if (checked > 0) return `${itext(checked)}${unitSuffix}`;
    return t("inspectionScope.progressUnknown");
  }
  return `${itext(checked)}/${itext(row.total)}${unitSuffix}`;
}

function inspectionScopeReasonsHtml(reasons) {
  const items = (reasons || []).map((item) => String(item ?? "").trim()).filter(Boolean);
  if (!items.length) return `<span class="muted">—</span>`;
  return `<ul class="supply-chain-evidence">${items.map((item) => `<li class="mono">${escHtml(item)}</li>`).join("")}</ul>`;
}

function inspectionScopeSummaryText(meta, rows) {
  if (!meta?.hasSource) return t("inspectionScope.summaryEmpty");
  if (meta.legacy) return t("inspectionScope.summaryLegacy");
  if (meta.fieldPresent && !rows.length) return t("inspectionScope.summaryEmptyRecorded");
  if (inspectionScopeIsIncomplete(meta, rows)) return t("inspectionScope.summaryIncomplete");
  return t("inspectionScope.summaryComplete");
}

function renderInspectionScopeTable(meta, rows) {
  if (!meta?.hasSource) {
    return `<p class="muted inspection-scope-empty" role="status">${escHtml(t("inspectionScope.empty"))}</p>`;
  }
  let banner = "";
  if (meta.legacy) {
    banner = `<p class="notice inspection-scope-legacy" role="note">${escHtml(t("inspectionScope.legacyBanner"))}</p>`;
  } else if (meta.fieldPresent && !rows.length) {
    banner = `<p class="notice inspection-scope-empty-recorded" role="note">${escHtml(t("inspectionScope.emptyRecordedBanner"))}</p>`;
  }
  const body = rows
    .map((row) => {
      const blind = inspectionScopeBlindSpot(row.area);
      const blindCell = blind
        ? `<span class="inspection-scope-blind">${escHtml(blind)}</span>`
        : `<span class="muted">—</span>`;
      return `<tr>
        <th scope="row">${escHtml(inspectionScopeAreaLabel(row.area))}</th>
        <td><span class="sec-pill ${pillClass(inspectionScopeDisplayState(row))}">${escHtml(statusLabel(inspectionScopeDisplayState(row)))}</span></td>
        <td class="mono">${escHtml(formatInspectionScopeProgress(row))}</td>
        <td>${inspectionScopeReasonsHtml(row.reasons)}</td>
        <td>${blindCell}</td>
      </tr>`;
    })
    .join("");
  const table = rows.length
    ? `<table class="dna-table inspection-scope-table" aria-describedby="inspection-scope-security-title">
      <caption class="sr-only">${escHtml(t("inspectionScope.tableCaption"))}</caption>
      <thead><tr>
        <th scope="col">${escHtml(t("inspectionScope.col.area"))}</th>
        <th scope="col">${escHtml(t("inspectionScope.col.state"))}</th>
        <th scope="col">${escHtml(t("inspectionScope.col.progress"))}</th>
        <th scope="col">${escHtml(t("inspectionScope.col.reasons"))}</th>
        <th scope="col">${escHtml(t("inspectionScope.col.blind"))}</th>
      </tr></thead>
      <tbody>${body}</tbody>
    </table>`
  : "";
  return `${banner}${table}`;
}

function renderInspectionScopeSecurityPanel() {
  const metaBundle = inspectionScopeMetaFromReport(lastReport);
  const summary = $("inspection-scope-security-summary");
  if (summary) summary.textContent = inspectionScopeSummaryText(metaBundle, metaBundle.rows);
  const hint = $("inspection-scope-security-hint");
  if (hint) hint.textContent = t("inspectionScope.hint");
  const note = $("inspection-scope-benchmark-note");
  if (note) note.textContent = t("inspectionScope.benchmarkNote");
  const card = $("inspection-scope-security-card");
  if (card) card.setAttribute("aria-busy", requestBusy && metaBundle.hasSource ? "true" : "false");
  const host = $("inspection-scope-security-host");
  if (!host) return;
  host.innerHTML = renderInspectionScopeTable(metaBundle, metaBundle.rows);
}

function normalizeWeightComparison(raw) {
  if (!raw || typeof raw !== "object") {
    return { state: "not_checked", sampled_tensors: 0, eligible_tensors: 0, mean_cosine: null, cross_quantization: false, reasons: [] };
  }
  const reasons = Array.isArray(raw.reasons) ? raw.reasons.map((item) => String(item ?? "")).filter(Boolean) : [];
  const mean = raw.mean_cosine == null ? null : Number(raw.mean_cosine);
  return {
    state: typeof raw.state === "string" && raw.state ? raw.state : "not_checked",
    sampled_tensors: Number.isFinite(Number(raw.sampled_tensors)) ? Number(raw.sampled_tensors) : 0,
    eligible_tensors: Number.isFinite(Number(raw.eligible_tensors)) ? Number(raw.eligible_tensors) : 0,
    mean_cosine: Number.isFinite(mean) ? mean : null,
    cross_quantization: Boolean(raw.cross_quantization),
    reasons,
  };
}

function renderWeightComparisonBlock(result) {
  const fieldPresent = result && Object.prototype.hasOwnProperty.call(result, "weight_comparison");
  const wc = normalizeWeightComparison(fieldPresent ? result.weight_comparison : null);
  const legacy = Boolean(result) && !fieldPresent;
  const meanText = wc.mean_cosine == null ? "—" : ntext(wc.mean_cosine, 4);
  const banner = legacy ? `<p class="notice" role="note">${escHtml(t("weightComparison.legacyBanner"))}</p>` : "";
  const reasons = wc.reasons.length
    ? `<ul class="supply-chain-evidence">${wc.reasons.map((item) => `<li class="mono">${escHtml(item)}</li>`).join("")}</ul>`
    : `<span class="muted">—</span>`;
  const notes = `<ul class="muted small weight-comparison-notes">
    <li>${escHtml(t("weightComparison.noteCrossQuant"))}</li>
    <li>${escHtml(t("weightComparison.notePrefixSample"))}</li>
  </ul>`;
  return `<section class="card weight-comparison-card" aria-labelledby="weight-comparison-title">
    <div class="card-row">
      <h3 id="weight-comparison-title">${escHtml(t("weightComparison.title"))}</h3>
      <span class="sec-pill ${pillClass(wc.state)}">${escHtml(statusLabel(wc.state))}</span>
    </div>
    ${banner}
    <p class="muted">${escHtml(t("weightComparison.lead"))}</p>
    <div class="table-wrap"><table class="dna-table">
      <tbody>
        <tr><th scope="row">${escHtml(t("weightComparison.sampled"))}</th><td class="mono">${escHtml(`${itext(wc.sampled_tensors)}/${itext(wc.eligible_tensors)}`)} ${escHtml(t("weightComparison.tensorUnit"))}</td></tr>
        <tr><th scope="row">${escHtml(t("weightComparison.meanCosine"))}</th><td class="mono">${escHtml(meanText)}</td></tr>
        <tr><th scope="row">${escHtml(t("weightComparison.crossQuant"))}</th><td>${wc.cross_quantization ? escHtml(t("weightComparison.crossQuantYes")) : escHtml(t("weightComparison.crossQuantNo"))}</td></tr>
        <tr><th scope="row">${escHtml(t("weightComparison.reasons"))}</th><td>${reasons}</td></tr>
      </tbody>
    </table></div>
    ${notes}
  </section>`;
}

function formatThetaSamplingLine(theta) {
  const sampling = theta?.sampling;
  if (!sampling || typeof sampling !== "object") return "";
  const limits = sampling.limits && typeof sampling.limits === "object" ? sampling.limits : {};
  const sampledBytes = formatBytes(sampling.sampled_bytes);
  const maxBytes = limits.max_bytes != null ? formatBytes(limits.max_bytes) : "—";
  const tensorPart =
    sampling.total_tensors != null
      ? `${itext(sampling.sampled_tensors)}/${itext(sampling.total_tensors)}`
      : itext(sampling.sampled_tensors);
  return t("theta.samplingLine", { tensors: tensorPart, bytes: `${sampledBytes} / ${maxBytes}` });
}
// === end scope-ui ===

const SEC_MINI = [
  ["sec.uncensored", "uncensored_status"],
  ["sec.addedLayers", "added_layers_status"],
  ["sec.addedPatches", "added_patches_status"],
  ["sec.outputAlter", "output_altering_status"],
];

const SEC_CATS = [
  { category: "uncensored", titleKey: "sec.uncensored", statusKey: "uncensored_status", fallbackBlock: "blocks" },
  { category: "added_layer", titleKey: "sec.addedLayers", statusKey: "added_layers_status", fallbackBlock: "ple" },
  { category: "added_patch", titleKey: "sec.addedPatches", statusKey: "added_patches_status", fallbackBlock: "head" },
  { category: "output_altering", titleKey: "sec.outputAlter", statusKey: "output_altering_status", fallbackBlock: "blocks" },
  { category: "file_guard", titleKey: "sec.fileGuard", statusKey: "file_guard_status", fallbackBlock: "embed" },
];

function methodLabel(key) {
  const ik = `method.${key}`;
  const tr = t(ik);
  return tr !== ik ? tr : key;
}

function blockLabel(blockId) {
  const ik = `block.${blockId}`;
  const tr = t(ik);
  if (tr !== ik) return tr;
  const def = BLOCK_DEFS.find((b) => b.id === blockId);
  return def?.label || blockId;
}

function syncGenreChips() {
  document.querySelectorAll(".genre-chip[data-genre]").forEach((btn) => {
    const labelSpan = btn.querySelector("span:not(.chip-count)");
    if (labelSpan && window.ModelGenomeI18n) {
      labelSpan.textContent = window.ModelGenomeI18n.genreLabel(btn.dataset.genre || "");
    }
  });
}

let lastReport = null;
let activeJobId = null;
let jobPollTimer = null;
let lastCompareResult = null;
let comparePending = false;
let diagnoseReport = null;
let diagnoseState = "loading";
let activeView = 0;
let selectedBlockId = "blocks";
let selectedExpertKey = "";
let expertLayer = "all";
let expertMode = "genre";
let expertGenre = "all";
let lastLabel = "";
let requestBusy = false;
let toastTimer = 0;
let lastPickedPath = "";
let filePickBusy = false;

function $(id) {
  return document.getElementById(id);
}

// innerHTML へ入れる動的文字列はここを通す。属性も本文も同じ規則にする。
function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function escMultiline(str) {
  return escHtml(str).replace(/\n/g, "<br>");
}

// color_hint は API 由来。hex 以外を style に入れると CSS 注入になる。
function safeColor(value, fallback) {
  const text = String(value ?? "");
  return /^#[0-9a-fA-F]{3,8}$/.test(text) ? text : fallback;
}

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

function clampPct(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(100, Math.max(0, n));
}

function ntext(value, digits) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (digits == null) return String(n);
  return n.toFixed(digits);
}

function itext(value) {
  const n = Number(value);
  return Number.isInteger(n) ? String(n) : "—";
}

function layerLabel(layer) {
  const n = Number(layer);
  if (!Number.isInteger(n)) return "—";
  if (n < 0) return `L${n}`;
  return `L${String(n).padStart(2, "0")}`;
}

function statusLabel(status) {
  if (!status) return "—";
  const key = `status.${status}`;
  const translated = t(key);
  if (translated !== key) return translated;
  return STATUS_LABEL[status] || String(status);
}

function pillClass(status) {
  return PILL_CLASS.includes(status) ? status : "unknown";
}

function sevClass(severity) {
  return ["high", "medium", "low", "info"].includes(severity) ? severity : "info";
}

function statusColor(status) {
  if (status === "modified") return "#fb7185";
  if (status === "warning") return "#fbbf24";
  if (status === "clean") return "#34d399";
  return "#00d4ff";
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    el.hidden = true;
  }, 2400);
}

function paint(el, text, tone) {
  el.textContent = text;
  el.classList.remove("danger-text", "ok-text", "warn-text");
  if (tone) el.classList.add(tone);
}

function setBusy(on) {
  requestBusy = on;
  lockFilePick(on);
}

function applyViewVisibility() {
  if (settingsOpen) {
    $("view-overview").hidden = true;
    $("view-architecture").hidden = true;
    $("view-dna").hidden = true;
    $("view-security").hidden = true;
    $("view-experts").hidden = true;
    $("view-layers").hidden = true;
    $("view-patches").hidden = true;
    $("view-settings").hidden = false;
    return;
  }
  $("view-settings").hidden = true;
  $("view-overview").hidden = activeView !== 0;
  $("view-architecture").hidden = activeView !== 1;
  $("view-dna").hidden = activeView !== 2;
  $("view-security").hidden = activeView !== 3;
  $("view-experts").hidden = activeView !== 4;
  $("view-layers").hidden = activeView !== 5;
  $("view-patches").hidden = activeView !== 6;
}

function syncSettingsNavActive() {
  const btn = $("open-settings-btn");
  if (btn) btn.classList.toggle("active", settingsOpen);
}

function updateCrumb() {
  const name = lastLabel || t("brand.unselected");
  $("breadcrumb").textContent = settingsOpen
    ? t("crumb.settings")
    : t("crumb.pattern", { name, view: viewLabel(activeView) });
}

function setView(index) {
  settingsOpen = false;
  activeView = index;
  renderNav();
  applyViewVisibility();
  syncSettingsNavActive();
  updateCrumb();
  if (index === 2) loadUserReferences();
}

function openSettings() {
  settingsOpen = true;
  renderNav();
  applyViewVisibility();
  syncSettingsNavActive();
  updateCrumb();
  loadThetaSettings();
}

function formatBytes(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let u = 0;
  let x = v;
  while (x >= 1024 && u < units.length - 1) {
    x /= 1024;
    u += 1;
  }
  return `${x.toFixed(u >= 2 ? 1 : 0)} ${units[u]}`;
}

async function loadThetaSettings() {
  const hint = $("theta-settings-hint");
  if (hint) hint.textContent = t("settings.loadingList");
  try {
    const res = await apiFetch("/api/settings/theta");
    if (!res.ok) throw new Error("settings failed");
    thetaSettingsCache = await readBody(res);
    renderThetaSettings();
    await loadDiagnose();
  } catch {
    if (hint) hint.textContent = t("settings.loadError");
  }
}

function renderThetaSettings() {
  const host = $("theta-model-list");
  const dirEl = $("theta-models-dir");
  const hint = $("theta-settings-hint");
  if (!host || !thetaSettingsCache) return;
  if (dirEl) dirEl.textContent = thetaSettingsCache.models_dir || "—";
  const active = thetaSettingsCache.active_variant;
  if (hint) {
    hint.textContent = active ? t("settings.activeHint", { active }) : t("settings.inactiveHint");
  }
  host.innerHTML = (thetaSettingsCache.models || [])
    .map((m) => {
      const deployed = m.installed || m.state === "deployed";
      const partial = m.state === "partial";
      const badge = deployed
        ? `<span class="badge ok">${escHtml(t("settings.badge.deployed"))}</span>`
        : partial
          ? `<span class="badge warn">${escHtml(t("settings.badge.partial"))}</span>`
          : `<span class="badge muted">${escHtml(t("settings.badge.missing"))}</span>`;
      const rec = m.recommended ? `<span class="badge rec">${escHtml(t("settings.badge.rec"))}</span>` : "";
      const activeMark = m.active ? `<span class="badge active">${escHtml(t("settings.badge.active"))}</span>` : "";
      const disk = m.bytes_on_disk ? t("settings.disk", { size: formatBytes(m.bytes_on_disk) }) : "";
      const dlBtn = deployed
        ? ""
        : `<button type="button" class="btn-primary small theta-dl-btn" data-variant="${escHtml(m.variant_id)}">${escHtml(t("settings.download"))}</button>`;
      const useBtn =
        deployed && !m.active
          ? `<button type="button" class="btn-ghost small theta-use-btn" data-variant="${escHtml(m.variant_id)}">${escHtml(t("settings.use"))}</button>`
          : "";
      const delBtn = deployed || partial
        ? `<button type="button" class="btn-danger small theta-del-btn" data-variant="${escHtml(m.variant_id)}">${escHtml(t("common.delete"))}</button>`
        : "";
      return `<article class="card theta-settings-card" data-variant="${escHtml(m.variant_id)}">
        <div class="card-row">
          <h2>${escHtml(m.title)} ${rec} ${badge} ${activeMark}</h2>
          <span class="muted small">${escHtml(t("settings.approxGb", { gb: String(m.size_gb) }))}</span>
        </div>
        <p class="muted">${escHtml(m.effect)}</p>
        <p class="muted small">${escHtml(m.hf_model_repo)} + population (${escHtml(m.population_dataset)})</p>
        ${disk ? `<p class="muted small">${escHtml(disk)}</p>` : ""}
        <div class="theta-settings-actions">${dlBtn}${useBtn}${delBtn}</div>
      </article>`;
    })
    .join("");
}

function stopThetaDownloadPoll() {
  if (thetaDownloadPoll) {
    clearInterval(thetaDownloadPoll);
    thetaDownloadPoll = null;
  }
}

async function pollThetaDownload() {
  const jobId = thetaDownloadJobId;
  if (!jobId) {
    stopThetaDownloadPoll();
    return;
  }
  if (thetaDownloadPollBusy) return;
  thetaDownloadPollBusy = true;
  try {
    const res = await apiFetch(`/api/settings/theta/download/${encodeURIComponent(jobId)}`);
    if (res.status === 404) {
      // サーバ再起動などでジョブが消えた。永久にポーリングし続けない。
      stopThetaDownloadPoll();
      if (thetaDownloadJobId === jobId) thetaDownloadJobId = null;
      const card = $("theta-download-card");
      if (card) card.hidden = true;
      toast(t("settings.dlFailed"));
      await loadThetaSettings();
      return;
    }
    if (!res.ok) return;
    const job = await readBody(res);
    if (thetaDownloadJobId !== jobId) return;
    const card = $("theta-download-card");
    const fill = $("theta-dl-fill");
    const label = $("theta-dl-label");
    if (card) card.hidden = false;
    const pct = Math.min(100, Number(job.progress_pct) || 0);
    if (fill) fill.style.width = `${pct}%`;
    if (label) {
      const cur = job.current_file ? ` — ${job.current_file}` : "";
      label.textContent = `${job.variant_id}: ${job.status} ${pct.toFixed(0)}%${cur}`;
    }
    if (["completed", "failed", "cancelled"].includes(job.status)) {
      stopThetaDownloadPoll();
      thetaDownloadJobId = null;
      await loadThetaSettings();
      if (job.status === "completed") toast(t("settings.dlDone"));
      else if (job.status === "failed") toast(job.error || t("settings.dlFailed"));
    }
  } catch {
    /* ignore transient */
  } finally {
    thetaDownloadPollBusy = false;
  }
}

async function startThetaDownload(variantId) {
  if (thetaDownloadJobId) {
    toast(t("settings.dlBusy"));
    return;
  }
  const res = await apiFetch("/api/settings/theta/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ variant_id: variantId }),
  });
  if (!res.ok) {
    const err = await readBody(res).catch(() => ({}));
    toast(err.detail || t("settings.dlStartFailed"));
    return;
  }
  const body = await readBody(res);
  thetaDownloadJobId = body.job_id;
  // 既存タイマーを必ず止めてから 1 本だけ張る（多重 setInterval 防止）。
  stopThetaDownloadPoll();
  thetaDownloadPollBusy = false;
  thetaDownloadPoll = setInterval(pollThetaDownload, 800);
  pollThetaDownload();
  toast(t("settings.dlStarted", { id: variantId }));
}

function renderNav() {
  const nav = $("nav-views");
  nav.innerHTML = "";
  const count = window.ModelGenomeI18n ? window.ModelGenomeI18n.viewKeys.length : 7;
  for (let index = 0; index < count; index += 1) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${index}: ${viewLabel(index)}`;
    if (!settingsOpen && index === activeView) button.classList.add("active");
    button.addEventListener("click", () => setView(index));
    nav.appendChild(button);
  }
}

function setDrawerTab(name) {
  $("drawer-panel-detail").hidden = name !== "detail";
  $("drawer-panel-evidence").hidden = name !== "evidence";
  $("drawer-panel-lineage").hidden = name !== "lineage";
  $("drawer-tabs").querySelectorAll("[data-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === name);
  });
}

function openBlockDetail(blockId) {
  selectedBlockId = BLOCK_IDS.includes(blockId) ? blockId : "blocks";
  setDrawerTab("detail");
  setView(1);
  renderArchitecture();
  renderDrawer();
}

// 計測系列が無いブロックでもカードの形を揃える。値は測っていないので平坦線にする。
function sparkSvg(values, color) {
  const nums = (Array.isArray(values) ? values : []).map(Number).filter((n) => Number.isFinite(n));
  const series = nums.length ? nums : [0.2, 0.2, 0.2, 0.2];
  const w = 88;
  const h = 28;
  const min = Math.min(...series);
  const max = Math.max(...series);
  const span = max - min || 1;
  const points = series
    .map((v, i) => {
      const x = series.length === 1 ? w / 2 : (i / (series.length - 1)) * (w - 4) + 2;
      const y = h - 4 - ((v - min) / span) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const stroke = safeColor(color, "#00d4ff");
  return `<svg class="spark-svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline points="${points}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}

function resolvedBlocks() {
  const byId = new Map((lastReport?.flow || []).map((node) => [node.id, node]));
  return BLOCK_DEFS.map((def) => {
    const node = byId.get(def.id) || {};
    return {
      id: def.id,
      label: (window.ModelGenomeI18n?.getLang() === "en" ? blockLabel(def.id) : node.label) || blockLabel(def.id),
      category: node.category || def.category,
      layer_range: node.layer_range || "",
      tensor_count: node.tensor_count || 0,
      quant_summary: node.quant_summary || "",
      status: node.status || "clean",
      badges: node.badges || [],
      sparkline: node.sparkline || [],
      tensors_preview: node.tensors_preview || [],
      summary:
        window.ModelGenomeI18n?.getLang() === "en"
          ? (node.tensor_count || 0) > 0
            ? t("drawer.summaryText", { range: node.layer_range || def.id, n: node.tensor_count || 0 })
            : t("drawer.summaryEmpty")
          : node.summary || "",
      evidence: node.evidence || "",
    };
  });
}

function selectedBlock() {
  return resolvedBlocks().find((block) => block.id === selectedBlockId) || resolvedBlocks()[2];
}

function focusNotableBlock() {
  const hit = resolvedBlocks().find((block) => block.status === "modified" || block.status === "warning");
  selectedBlockId = hit ? hit.id : "blocks";
}

function blockCard(block) {
  const status = ["clean", "modified", "warning"].includes(block.status) ? block.status : "clean";
  const badges = (block.badges || []).map((badge) => `<span class="badge">${escHtml(badge)}</span>`).join("");
  const selected = block.id === selectedBlockId;
  const meta = [block.layer_range, block.tensor_count ? `${block.tensor_count} tensors` : "", block.quant_summary]
    .filter(Boolean)
    .map((part) => escHtml(part))
    .join(" · ");
  return `<button type="button" class="block${selected ? " selected" : ""}" data-block-id="${block.id}" aria-pressed="${selected ? "true" : "false"}">
      <span class="block-main">
        <span class="block-title">${escHtml(block.label)} <span class="badge st-${status}">${escHtml(statusLabel(status))}</span>${badges}</span>
        <span class="block-meta">${meta || "—"}</span>
      </span>
      <span class="spark-box">${sparkSvg(block.sparkline, statusColor(status))}</span>
    </button>`;
}

function renderArchitecture() {
  const cards = resolvedBlocks().map((block, index, all) => {
    const card = blockCard(block);
    return index === all.length - 1 ? card : `${card}<div class="flow-arrow"></div>`;
  });
  $("flow-canvas").innerHTML = cards.join("");
}

function renderComposition(bar, legend, segments) {
  bar.innerHTML = "";
  legend.innerHTML = "";
  (segments || []).forEach((seg) => {
    const color = safeColor(seg.color_hint, "#00d4ff");
    const width = clampPct(seg.pct);
    const pctLabel = Number.isFinite(Number(seg.pct)) ? Number(seg.pct).toFixed(1) : "0.0";
    const segEl = document.createElement("div");
    segEl.className = "dna-comp-seg";
    segEl.style.width = `${width}%`;
    segEl.style.background = color;
    segEl.title = `${seg.label || ""}: ${pctLabel}%`;
    bar.appendChild(segEl);

    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = "dna-swatch";
    swatch.style.background = color;
    const strong = document.createElement("strong");
    strong.textContent = `${pctLabel}%`;
    item.appendChild(swatch);
    item.appendChild(document.createTextNode(` ${seg.label || ""} `));
    item.appendChild(strong);
    const count = Number(seg.tensor_count);
    if (Number.isFinite(count) && count > 0) item.appendChild(document.createTextNode(t("dna.tensorCountUnit", { n: count })));
    legend.appendChild(item);
  });
}

function primaryText(lineage) {
  if (!lineage) return t("overview.unanalyzed");
  const hasBody = lineage.top_candidates?.length || lineage.composition?.length || lineage.primary_match;
  if (!hasBody) return t("dna.primary.none");
  if (lineage.primary_match) {
    return `${t("kpi.dna")}: ${lineage.primary_match} (${ntext(lineage.primary_pct, 1)}%)`;
  }
  return t("dna.primary.candidates");
}

function candidateRows(candidates, analyzed) {
  if (!analyzed) {
    return `<tr><td colspan="5" class="muted">${escHtml(t("dna.tableEmpty"))}</td></tr>`;
  }
  if (!candidates?.length) {
    return `<tr><td colspan="5" class="muted">${escHtml(t("dna.tableNoMatch"))}</td></tr>`;
  }
  return candidates.slice(0, 5).map((candidate, index) => {
    const pct = clampPct(candidate.similarity_pct);
    const method = methodLabel(candidate.method) || candidate.method || "—";
    return `<tr>
      <td>#${index + 1}</td>
      <td><strong>${escHtml(candidate.model_id)}</strong><div class="muted">${escHtml(candidate.repo || "")}</div></td>
      <td class="pct-cell">${escHtml(ntext(candidate.similarity_pct, 1))}%<span class="pct-bar"><span class="pct-fill" style="width:${pct.toFixed(1)}%"></span></span></td>
      <td><span class="method-pill">${escHtml(method)}</span></td>
      <td class="muted">${escHtml(candidate.evidence || "—")}</td>
    </tr>`;
  }).join("");
}

function renderDna() {
  const lineage = lastReport?.dna_lineage;
  $("dna-primary-badge").textContent = primaryText(lineage);
  $("dna-method").textContent = lineage?.method_summary || "";
  renderComposition($("dna-comp-bar"), $("dna-comp-legend"), lineage?.composition || []);
  $("dna-table-body").innerHTML = candidateRows(lineage?.top_candidates, Boolean(lastReport));
}

async function loadUserReferences() {
  const bodyEl = $("references-user-body");
  if (!bodyEl) return;
  try {
    const res = await apiFetch("/api/references");
    const body = await readBody(res);
    const rows = body.user || [];
    if (!rows.length) {
      bodyEl.innerHTML = `<tr><td colspan="5" class="muted">${escHtml(t("dna.noUserRefs"))}</td></tr>`;
      return;
    }
    bodyEl.innerHTML = rows
      .map(
        (row) => `<tr>
      <td><strong>${escHtml(row.model_id)}</strong></td>
      <td>${escHtml(row.arch || "—")}</td>
      <td>${escHtml(String(row.hash_count ?? 0))}</td>
      <td class="muted">${escHtml(row.repo || "")}</td>
      <td><button type="button" class="btn small danger" data-del-ref="${encodeURIComponent(row.model_id)}">${escHtml(t("common.delete"))}</button></td>
    </tr>`
      )
      .join("");
  } catch (err) {
    bodyEl.innerHTML = `<tr><td colspan="5" class="muted">${escHtml(t("dna.refsLoadError"))}</td></tr>`;
  }
}

async function enrollCurrentModel() {
  const path = $("path-input").value.trim();
  const modelId = $("enroll-model-id").value.trim();
  const repo = $("enroll-repo").value.trim();
  const deep = Boolean($("enroll-deep")?.checked);
  const statusEl = $("enroll-status");
  if (!path || !modelId) {
    if (statusEl) statusEl.textContent = t("dna.enrollNeedFields");
    return;
  }
  if (statusEl) statusEl.textContent = t("dna.enrolling");
  try {
    const res = await apiFetch("/api/references/enroll", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, model_id: modelId, repo, deep }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      if (statusEl) statusEl.textContent = errorDetail(body, t("dna.enrollFailed"));
      return;
    }
    if (statusEl) {
      statusEl.textContent = t("dna.enrollDone", { id: body.model_id, n: body.tensor_hashes });
    }
    toast(t("dna.enrollToast"));
    await loadUserReferences();
  } catch (err) {
    if (statusEl) statusEl.textContent = t("dna.enrollReqError");
  }
}

function alertCount(sec) {
  return (sec?.findings || []).filter((finding) => finding.status === "detected" || finding.status === "warning").length;
}

function renderOverview() {
  const lineage = lastReport?.dna_lineage;
  const sec = lastReport?.security_inspection;
  const meta = lastReport?.metadata || {};
  const summary = lastReport?.expert_summary;
  if (!lastReport) {
    paint($("kpi-dna"), "—");
    paint($("kpi-sec"), "—");
    paint($("kpi-tensors"), "—");
    paint($("kpi-moe"), "—");
  } else {
    const pct = ntext(lineage?.primary_pct, 1);
    paint($("kpi-dna"), pct === "—" ? "—" : `${pct}%`);
    const alerts = alertCount(sec);
    paint($("kpi-sec"), String(alerts), alerts > 0 ? "danger-text" : "ok-text");
    paint($("kpi-tensors"), meta.tensor_count == null ? "—" : ntext(meta.tensor_count));
    const modified = summary?.modified_count ?? 0;
    paint($("kpi-moe"), ntext(modified), Number(modified) > 0 ? "warn-text" : "ok-text");
  }
  $("overview-dna-primary").textContent = primaryText(lineage);
  renderComposition($("overview-comp-bar"), $("overview-comp-legend"), lineage?.composition || []);
  renderAxes(lastReport?.axes);
  $("overview-guard").innerHTML = guardHtml(lastReport?.file_guard, sec);
  fillGates($("overview-gates"));
  if (window.ModelGenomeSchematic) {
    window.ModelGenomeSchematic.render(lastReport, schematicHooks());
  }
}

function schematicHooks() {
  return {
    onBlockClick(blockId) {
      openBlockDetail(blockId);
    },
    onGenreClick(genre) {
      expertGenre = genre;
      setView(4);
      renderExperts();
      setDrawerTab("detail");
      renderDrawer();
    },
    onExpertsClick() {
      setView(4);
    },
  };
}

function guardHtml(fileGuard, sec) {
  if (!fileGuard || !Object.keys(fileGuard).length) {
    return `<p class="muted">${escHtml(t("overview.guardHint"))}</p>`;
  }
  const status = sec?.file_guard_status || (fileGuard.unchanged ? "clean" : "detected");
  let verdict = "—";
  if (fileGuard.unchanged === true) verdict = t("guard.unchanged");
  if (fileGuard.unchanged === false) verdict = t("guard.changed");
  return `<div class="kv"><span>${escHtml(t("guard.state"))}</span><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></div>
    <div class="kv"><span>${escHtml(t("guard.verdict"))}</span><span>${escHtml(verdict)}</span></div>
    <div class="kv"><span>before</span><span class="mono">${escHtml(fileGuard.before_sha256 || "—")}</span></div>
    <div class="kv"><span>after</span><span class="mono">${escHtml(fileGuard.after_sha256 || "—")}</span></div>
    <div class="kv"><span>size</span><span class="mono">${escHtml(fileGuard.size ?? "—")}</span></div>`;
}

// 5 軸は独立した判定のまま出す。一致率や検出件数と足し合わせない。
function renderAxes(axes) {
  const html = AXIS_ORDER.map(([key, labelKey]) => {
    const raw = axes ? axes[key] : "";
    const value = raw == null || raw === "" ? "—" : String(raw);
    return `<dt>${escHtml(t(labelKey))}</dt><dd>${escHtml(value)}</dd>`;
  }).join("");
  $("overview-axes").innerHTML = html;
  $("axis-list").innerHTML = html;
}

function findingByCategory(sec, category) {
  return (sec?.findings || []).find((finding) => finding.category === category) || null;
}

function renderSecurityMini(sec) {
  const host = $("sidebar-sec-list");
  host.innerHTML = "";
  SEC_MINI.forEach(([labelKey, key]) => {
    const status = sec?.[key] || "";
    const row = document.createElement("button");
    row.type = "button";
    row.className = "sec-mini-row";
    row.innerHTML = `<span>${escHtml(t(labelKey))}</span><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span>`;
    row.addEventListener("click", () => setView(3));
    host.appendChild(row);
  });
}

function securityFindingGuide(cat, status) {
  if (!status) return "";
  const specific = `sec.guide.${cat.category}.${status}`;
  const generic = `sec.guide._any.${status}`;
  let text = t(specific);
  if (text === specific) text = t(generic);
  if (text === generic) return "";
  return text;
}

function securityCard(cat, sec) {
  const finding = findingByCategory(sec, cat.category) || {};
  const status = finding.status || sec?.[cat.statusKey] || "";
  const jump = BLOCK_IDS.includes(finding.target_block_id) ? finding.target_block_id : cat.fallbackBlock;
  const layers = (finding.affected_layers || []).map((layer) => escHtml(layer)).join(", ") || "—";
  const tensors = (finding.affected_tensors || []).map((name) => escHtml(name)).join(", ") || "—";
  const guide = securityFindingGuide(cat, status);
  const guideHtml = guide ? `<p class="muted small sec-finding-guide">${escHtml(guide)}</p>` : "";
  const strongWarn =
    finding.severity === "high" && (status === "detected" || status === "warning")
      ? `<p class="sec-finding-strong-warn" role="note">${escHtml(t("sec.guide.strongAttention"))}</p>`
      : "";
  return `<article class="sec-finding ${sevClass(finding.severity)}">
      <div class="card-row">
        <strong>${escHtml(finding.title || t(cat.titleKey))}</strong>
        <span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span>
      </div>
      ${guideHtml}${strongWarn}
      <div class="spec-grid">
        <div class="spec-item"><span class="k">${escHtml(t("secfinding.impact"))}</span><span class="v">${escHtml(finding.impact_scope || "—")}</span></div>
        <div class="spec-item"><span class="k">${escHtml(t("secfinding.layers"))}</span><span class="v">${layers}</span></div>
      </div>
      <div class="mono">${tensors}</div>
      <p>${escMultiline(finding.evidence || "—")}</p>
      <button type="button" class="btn-ghost small" data-jump-block="${jump}">${escHtml(t("security.jumpBlock"))}</button>
    </article>`;
}

function renderSecurityHeadline(sec, supplyRows, scopeBundle) {
  const headline = $("security-headline");
  headline.classList.remove("ok-text", "warn-text", "danger-text");
  if (!lastReport) {
    headline.textContent = t("overview.unanalyzed");
    return;
  }
  const scopeMeta = scopeBundle || inspectionScopeMetaFromReport(lastReport);
  const alerts = alertCount(sec);
  const scAlerts = supplyChainReviewCount(supplyRows);
  const total = alerts + scAlerts;
  if (total > 0) {
    headline.textContent = t("security.review", { n: total });
    headline.classList.add("danger-text");
    return;
  }
  if (inspectionScopeIsIncomplete(scopeMeta, scopeMeta.rows) || supplyChainIsIncomplete(supplyRows)) {
    headline.textContent = inspectionScopeIsIncomplete(scopeMeta, scopeMeta.rows)
      ? t("inspectionScope.headlineIncomplete")
      : t("supplyChain.headlineIncomplete");
    headline.classList.add("warn-text");
    return;
  }
  headline.textContent = t("security.none");
  headline.classList.add("ok-text");
}

function renderSecurityCards(sec, supplyRows, scopeBundle) {
  $("security-findings-host").innerHTML = SEC_CATS.map((cat) => securityCard(cat, sec)).join("");
  renderSecurityHeadline(
    sec,
    supplyRows || normalizeSupplyChainRows(lastReport?.supply_chain),
    scopeBundle || inspectionScopeMetaFromReport(lastReport),
  );
}

function renderSecurity() {
  const sec = lastReport?.security_inspection;
  const supplyRows = normalizeSupplyChainRows(lastReport?.supply_chain);
  const scopeBundle = inspectionScopeMetaFromReport(lastReport);
  renderSupplyChainSecurityPanel();
  renderInspectionScopeSecurityPanel();
  renderSecurityMini(sec);
  renderSecurityCards(sec, supplyRows, scopeBundle);
}

function expertKey(cell) {
  const layer = Number(cell?.layer);
  const index = Number(cell?.expert_index);
  if (!Number.isInteger(layer) || !Number.isInteger(index)) return "";
  return `${layer}:${index}`;
}

function sampledLayers(data) {
  const raw = data?.expert_summary?.sampled_layers;
  const fromSummary = Array.isArray(raw) ? raw.map(Number).filter((n) => Number.isInteger(n)) : [];
  if (fromSummary.length) return fromSummary;
  const found = new Set();
  (data?.experts || []).forEach((cell) => {
    const n = Number(cell.layer);
    if (Number.isInteger(n)) found.add(n);
  });
  return [...found].sort((a, b) => a - b);
}

function orderedExperts(experts) {
  const filtered = (experts || []).filter((cell) => {
    if (!expertKey(cell)) return false;
    if (expertLayer !== "all" && Number(cell.layer) !== Number(expertLayer)) return false;
    if (expertGenre !== "all" && cell.genre !== expertGenre) return false;
    return true;
  });
  const copy = filtered.slice();
  if (expertMode === "index") {
    copy.sort((a, b) => a.expert_index - b.expert_index || a.layer - b.layer);
  } else if (expertMode === "heat") {
    copy.sort((a, b) => Number(b.modified) - Number(a.modified) || a.layer - b.layer || a.expert_index - b.expert_index);
  } else if (expertMode === "impact") {
    const rank = { high: 0, medium: 1, low: 2 };
    copy.sort((a, b) => (rank[a.output_impact] ?? 9) - (rank[b.output_impact] ?? 9) || Number(b.router_norm) - Number(a.router_norm));
  } else {
    copy.sort((a, b) => GENRES.indexOf(a.genre) - GENRES.indexOf(b.genre) || a.layer - b.layer || a.expert_index - b.expert_index);
  }
  return copy;
}

function currentExpert() {
  const list = orderedExperts(lastReport?.experts || []);
  if (!list.length) return null;
  return list.find((cell) => expertKey(cell) === selectedExpertKey) || list[0];
}

function cellColor(cell) {
  if (expertMode === "heat") return cell.modified ? "#fb7185" : "#34d399";
  if (expertMode === "impact") {
    if (cell.output_impact === "high") return "#fb7185";
    if (cell.output_impact === "medium") return "#fbbf24";
    return "#34d399";
  }
  return GENRE_COLORS[cell.genre] || "#64748b";
}

function cellOpacity(cell) {
  if (expertMode === "impact") {
    const norm = Number(cell.router_norm);
    if (!Number.isFinite(norm)) return 0.75;
    return Math.max(0.35, Math.min(1, norm / 4));
  }
  const confidence = Number(cell.confidence);
  if (!Number.isFinite(confidence)) return 0.7;
  return Math.max(0.35, Math.min(1, 0.35 + confidence * 0.65));
}

function expertButton(cell, selectedKey, forceGenre) {
  const key = expertKey(cell);
  const gLabel = cell.genre && window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(cell.genre) : cell.genre || "";
  const title = escHtml(`${layerLabel(cell.layer)} #${itext(cell.expert_index)} ${gLabel} ${cell.output_impact || ""}`);
  const selected = key === selectedKey ? " sel" : "";
  const modified = cell.modified ? " modified" : "";
  // サイドバーは常にジャンル色。4 モードは中央グリッドだけにかける。
  const color = forceGenre ? GENRE_COLORS[cell.genre] || "#64748b" : cellColor(cell);
  const opacity = forceGenre ? Math.max(0.35, Math.min(1, 0.35 + clamp01(cell.confidence) * 0.65)) : cellOpacity(cell);
  return `<button type="button" class="exp-cell${modified}${selected}" data-expert-key="${key}" style="background:${color};opacity:${opacity.toFixed(2)}" title="${title}"></button>`;
}

function fillLayerSelect() {
  const sel = $("exp-layer-sel");
  const layers = sampledLayers(lastReport);
  const want = expertLayer;
  const options = [`<option value="all">all</option>`].concat(
    layers.map((layer) => `<option value="${layer}">${layerLabel(layer)}</option>`)
  );
  sel.innerHTML = options.join("");
  expertLayer = want === "all" || layers.some((layer) => String(layer) === String(want)) ? String(want) : "all";
  sel.value = expertLayer;
}

function renderGenreChips(experts) {
  const counts = Object.fromEntries(GENRES.map((genre) => [genre, 0]));
  (experts || []).forEach((cell) => {
    if (expertLayer !== "all" && Number(cell.layer) !== Number(expertLayer)) return;
    if (counts[cell.genre] != null) counts[cell.genre] += 1;
  });
  $("exp-genre-chips").querySelectorAll(".genre-chip").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.genre === expertGenre);
    const count = btn.querySelector(".chip-count");
    if (count) count.textContent = String(counts[btn.dataset.genre] || 0);
  });
}

function renderModeTabs() {
  $("exp-mode-tabs").querySelectorAll("[data-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === expertMode);
  });
}

function renderExpertKpis(shown) {
  if (!lastReport) {
    paint($("kpi-exp-total"), "—");
    paint($("kpi-exp-entropy"), "—");
    paint($("kpi-exp-modified"), "—");
    paint($("kpi-exp-high"), "—");
    $("expert-summary-meta").textContent = "";
    return;
  }
  const summary = lastReport.expert_summary || {};
  const experts = lastReport.experts || [];
  const modified = summary.modified_count ?? experts.filter((cell) => cell.modified).length;
  const high = summary.high_impact_count ?? experts.filter((cell) => cell.output_impact === "high").length;
  paint($("kpi-exp-total"), ntext(summary.total_experts ?? experts.length));
  paint($("kpi-exp-entropy"), ntext(summary.router_entropy, 2));
  paint($("kpi-exp-modified"), ntext(modified), Number(modified) > 0 ? "danger-text" : "ok-text");
  paint($("kpi-exp-high"), ntext(high), Number(high) > 0 ? "warn-text" : "ok-text");
  $("expert-summary-meta").textContent = t("experts.summaryMeta", {
    shown,
    sampled: experts.length,
    total: summary.total_experts ?? experts.length,
  });
}

function renderExpertGrid(list, selectedKey) {
  const host = $("expert-full-grid");
  if (!list.length) {
    host.innerHTML = `<p class="muted empty-note">${escHtml(t("experts.noCells"))}</p>`;
    return;
  }
  let lastGenre = null;
  const html = list.map((cell) => {
    let header = "";
    if (expertMode === "genre" && expertGenre === "all" && cell.genre !== lastGenre) {
      lastGenre = cell.genre;
      const color = GENRE_COLORS[cell.genre] || "#64748b";
      const gLabel = cell.genre && window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(cell.genre) : cell.genre || t("experts.unclassified");
      header = `<div class="genre-label"><i class="dna-swatch" style="background:${color}"></i>${escHtml(gLabel)}</div>`;
    }
    return header + expertButton(cell, selectedKey, false);
  });
  host.innerHTML = html.join("");
}

function renderExpertMini(selectedKey) {
  const host = $("expert-preview");
  const list = (lastReport?.experts || [])
    .filter((cell) => expertKey(cell))
    .slice()
    .sort((a, b) => a.layer - b.layer || a.expert_index - b.expert_index)
    .slice(0, 32);
  if (!list.length) {
    host.innerHTML = `<p class="muted empty-note">${escHtml(t("experts.previewEmpty"))}</p>`;
    return;
  }
  host.innerHTML = list.map((cell) => expertButton(cell, selectedKey, true)).join("");
}

function affinityBars(scores) {
  return GENRES.map((genre) => {
    const value = clamp01(scores?.[genre]);
    const width = (value * 100).toFixed(1);
    const label = window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(genre) : genre;
    return `<div class="score-row">
        <div><span>${escHtml(label)}</span><span>${width}%</span></div>
        <div class="bar-track"><span class="bar-fill" style="width:${width}%;background:${GENRE_COLORS[genre]}"></span></div>
      </div>`;
  }).join("");
}

function renderExpertDetail(cell) {
  const body = $("expert-detail-body");
  const jump = $("btn-exp-block");
  const copy = $("btn-exp-copy");
  if (!cell) {
    body.innerHTML = `<p class="muted">${escHtml(t("experts.detailHint"))}</p>`;
    jump.disabled = true;
    copy.disabled = true;
    return;
  }
  jump.disabled = false;
  copy.disabled = false;
  const impact = ["high", "medium", "low"].includes(cell.output_impact) ? cell.output_impact : "low";
  const impactTone = impact === "high" ? "danger-text" : impact === "medium" ? "warn-text" : "ok-text";
  const tokens = (cell.anchor_tokens || []).map((token) => `<span class="token-chip">${escHtml(token)}</span>`).join("");
  const gLabel = cell.genre && window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(cell.genre) : cell.genre || "—";
  body.innerHTML = `<div class="card-row">
      <strong>${escHtml(layerLabel(cell.layer))} · Expert #${escHtml(itext(cell.expert_index))}</strong>
      <span class="sec-pill ${pillClass(cell.modified ? "modified" : cell.blake2b_status)}">${escHtml(cell.modified ? statusLabel("modified") : statusLabel(cell.blake2b_status))}</span>
    </div>
    <div class="spec-grid">
      <div class="spec-item"><span class="k">${escHtml(t("experts.detail.genre"))}</span><span class="v">${escHtml(gLabel)}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("experts.detail.quant"))}</span><span class="v">${escHtml(cell.quant_type || "—")}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("experts.detail.routerNorm"))}</span><span class="v">${escHtml(ntext(cell.router_norm, 3))}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("experts.detail.shared"))}</span><span class="v">${escHtml(ntext(cell.shared_overlap, 3))}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("experts.detail.impact"))}</span><span class="v ${impactTone}">${escHtml(impact.toUpperCase())}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("experts.detail.blake2b"))}</span><span class="v">${escHtml(statusLabel(cell.blake2b_status))}</span></div>
    </div>
    <div class="muted">${escHtml(t("experts.detail.affinities"))}</div>
    ${affinityBars(cell.genre_scores)}
    <div class="muted">${escHtml(t("experts.detail.anchors"))}</div>
    <div>${tokens || `<span class="muted">—</span>`}</div>`;
}

function renderExperts() {
  const experts = lastReport?.experts || [];
  fillLayerSelect();
  renderGenreChips(experts);
  renderModeTabs();
  const selected = currentExpert();
  selectedExpertKey = selected ? expertKey(selected) : "";
  const visible = orderedExperts(experts);
  renderExpertKpis(visible.length);
  renderExpertGrid(visible, selectedExpertKey);
  renderExpertMini(selectedExpertKey);
  renderExpertDetail(selected);
}

function focusExpert(key) {
  selectedExpertKey = key;
  expertLayer = "all";
  expertGenre = "all";
  renderExperts();
  setView(4);
}

function deltaRows(rows, analyzed) {
  if (!analyzed) return `<tr><td colspan="9" class="muted">${escHtml(t("layers.empty"))}</td></tr>`;
  if (!rows?.length) return `<tr><td colspan="9" class="muted">${escHtml(t("layers.noDeltas"))}</td></tr>`;
  return rows.map((row) => {
    const status = ["clean", "modified", "warning"].includes(row.status) ? row.status : "unknown";
    const tags = (row.tags || []).map((tag) => `<span class="tag">${escHtml(tag)}</span>`).join("") || "—";
    const samples = (row.sample_tensors || []).map((name) => escHtml(name)).join("<br>") || "—";
    const score = Number(row.delta_score);
    const pct = clampPct(Number.isFinite(score) && score <= 1 ? score * 100 : score);
    const color = status === "modified" ? "#fb7185" : status === "warning" ? "#fbbf24" : "#34d399";
    return `<tr>
      <td class="mono">${escHtml(layerLabel(row.layer))}</td>
      <td class="mono">${escHtml(row.block_id || "")}</td>
      <td>${escHtml(ntext(row.tensor_count))}</td>
      <td>${escHtml(ntext(row.modified_tensors))}</td>
      <td><div class="heat"><span style="width:${pct.toFixed(1)}%;background:${color}"></span></div></td>
      <td class="mono">${escHtml(row.refusal_projection == null ? "—" : ntext(row.refusal_projection, 2))}</td>
      <td>${tags}</td>
      <td class="mono">${samples}</td>
      <td><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></td>
    </tr>`;
  }).join("");
}

function renderLayers() {
  $("layer-delta-body").innerHTML = deltaRows(lastReport?.layer_deltas, Boolean(lastReport));
}

function monoList(items, emptyLabel) {
  const list = items || [];
  if (!list.length) return `<p class="muted">${escHtml(emptyLabel)}</p>`;
  return `<ul>${list.map((item) => `<li class="mono">${escHtml(item)}</li>`).join("")}</ul>`;
}

function compareResultBanners(meta) {
  const options = meta || {};
  const parts = [];
  if (options.pending) {
    const key = options.labelPrevious ? "compare.pendingWithPrevious" : "compare.pendingEmpty";
    parts.push(`<p class="notice compare-pending-banner" role="status">${escHtml(t(key))}</p>`);
  }
  if (options.labelPrevious && !options.pending) {
    parts.push(`<p class="muted compare-stale-banner" role="note">${escHtml(t("compare.previousResult"))}</p>`);
  }
  if (options.errorMessage) {
    parts.push(`<p class="status error" role="alert">${escHtml(options.errorMessage)}</p>`);
  }
  return parts.join("");
}

function renderCompare(result, meta) {
  viewGeneration.compare += 1;
  const supplyBlock = renderSupplyChainCompareBlock(result);
  const weightBlock = renderWeightComparisonBlock(result);
  const sample = (result.modified_sample || []).slice(0, 20).map((row) => `<tr>
      <td class="mono">${escHtml(row.name)}</td>
      <td class="mono">${escHtml(row.hash_a)}</td>
      <td class="mono">${escHtml(row.hash_b)}</td>
      <td>${escHtml(row.type_a)}</td>
      <td>${escHtml(row.type_b)}</td>
      <td>${escHtml(row.role)}</td>
    </tr>`).join("");
  const notes = (result.notes || []).map((note) => `<li>${escHtml(note)}</li>`).join("");
  $("compare-result").innerHTML = `${compareResultBanners(meta)}${supplyBlock}${weightBlock}<p><strong>${escHtml(
    t("compare.summary", {
      pct: ntext(result.similarity_pct, 1),
      common: ntext(result.common_tensors),
      identical: ntext(result.identical_tensors),
      modified: ntext(result.modified_tensors),
    }),
  )}</strong></p>
    <p class="muted">${escHtml(result.format_a)} / ${escHtml(result.format_b)} · A ${escHtml(result.path_a)} · B ${escHtml(result.path_b)}</p>
    <h3>${escHtml(t("compare.added"))}</h3>${monoList(result.added_in_b, t("common.none"))}
    <h3>${escHtml(t("compare.removed"))}</h3>${monoList(result.removed_in_b, t("common.none"))}
    <h3>${escHtml(t("compare.outputAlter"))}</h3>${monoList(result.output_altering_changes, t("common.none"))}
    <h3>${escHtml(t("compare.layerDiff"))}</h3>
    <div class="table-wrap"><table class="dna-table">
      <thead><tr><th>${escHtml(t("layers.col.layer"))}</th><th>${escHtml(t("layers.col.block"))}</th><th>${escHtml(t("layers.col.tensors"))}</th><th>${escHtml(t("layers.col.modified"))}</th><th>${escHtml(t("layers.col.delta"))}</th><th>${escHtml(t("layers.col.refusal"))}</th><th>${escHtml(t("layers.col.tags"))}</th><th>${escHtml(t("layers.col.sample"))}</th><th>${escHtml(t("layers.col.status"))}</th></tr></thead>
      <tbody>${deltaRows(result.layer_diffs, true)}</tbody>
    </table></div>
    ${sample ? `<h3>${escHtml(t("compare.modSample"))}</h3><div class="table-wrap"><table class="dna-table"><thead><tr><th>name</th><th>hash_a</th><th>hash_b</th><th>type_a</th><th>type_b</th><th>role</th></tr></thead><tbody>${sample}</tbody></table></div>` : ""}
    ${notes ? `<ul>${notes}</ul>` : ""}`;
}

function refusalSeries(data) {
  // null は未計測。Number(null) は 0 になり「拒否方向消失」に見えるので系列から外す。
  const fromDeltas = (data?.layer_deltas || [])
    .filter((row) => row.refusal_projection != null)
    .map((row) => ({ layer: Number(row.layer), v: Number(row.refusal_projection) }))
    .filter((point) => Number.isInteger(point.layer) && Number.isFinite(point.v));
  if (fromDeltas.length) return { source: "layer_deltas", points: fromDeltas };
  const backbone = (data?.flow || []).find((node) => node.id === "blocks");
  const spark = (backbone?.sparkline || [])
    .map((value, index) => ({ layer: index, v: Number(value) }))
    .filter((point) => Number.isFinite(point.v));
  if (spark.length) return { source: "flow", points: spark };
  return { source: "", points: [] };
}

function refusalSvg(points) {
  const w = 640;
  const h = 160;
  const vals = points.map((point) => point.v);
  const min = Math.min(0, ...vals);
  const max = Math.max(1, ...vals);
  const span = max - min || 1;
  const coords = points
    .map((point, index) => {
      const x = 36 + (points.length === 1 ? 0 : (index / (points.length - 1)) * (w - 52));
      const y = 16 + (1 - (point.v - min) / span) * (h - 40);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const yThresh = 16 + (1 - (0.15 - min) / span) * (h - 40);
  const dropped = vals.some((value) => value < 0.2);
  const stroke = dropped ? "#fb7185" : "#00d4ff";
  const first = layerLabel(points[0].layer);
  const last = layerLabel(points[points.length - 1].layer);
  return `<svg width="100%" viewBox="0 0 ${w} ${h}" role="img" aria-label="拒否方向射影">
      <line x1="36" y1="${yThresh.toFixed(1)}" x2="${w - 12}" y2="${yThresh.toFixed(1)}" stroke="#fb7185" stroke-dasharray="4 4"></line>
      <polyline points="${coords}" fill="none" stroke="${stroke}" stroke-width="2.2"></polyline>
      <text x="36" y="${h - 6}" fill="#94a3b8" font-size="10">${escHtml(first)}</text>
      <text x="${w - 48}" y="${h - 6}" fill="#94a3b8" font-size="10">${escHtml(last)}</text>
    </svg>`;
}

function patchCard(title, status, evidence, tensors) {
  const tone = status === "detected" || status === "warning" ? "high" : "info";
  return `<article class="sec-finding ${tone}">
      <div class="card-row"><strong>${escHtml(title)}</strong><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></div>
      <p>${escMultiline(evidence || "—")}</p>
      ${monoList(tensors, t("patches.noTensors"))}
    </article>`;
}

function renderPatches() {
  const axes = lastReport?.axes || {};
  const findings = lastReport?.security_inspection?.findings || [];
  const uncensored = findings.find((finding) => finding.category === "uncensored");
  const addedPatch = findings.find((finding) => finding.category === "added_patch");
  const patch = axes.patch_findings || "";
  const assessment = axes.security_assessment || "";
  $("patch-axis").textContent = lastReport
    ? `patch_findings: ${patch || "—"} / security_assessment: ${assessment || "—"}`
    : t("patches.lead");
  const series = refusalSeries(lastReport);
  $("refusal-chart").innerHTML = series.points.length
    ? `<p class="muted">${escHtml(t("patches.refusalSource", { src: series.source }))}</p>${refusalSvg(series.points)}`
    : `<p class="muted">${escHtml(t("patches.noRefusal"))}</p>`;
  const absent = t("patches.absent");
  const templateNotes = (lastReport?.notes || []).filter((note) => /template|jinja|chat_template/i.test(String(note)));
  const cards = [
    patchCard(
      t("patches.abliteration"),
      uncensored?.status || (patch === "abliteration_signature" ? "detected" : lastReport ? "clean" : ""),
      uncensored?.evidence || (patch === "abliteration_signature" ? t("patches.abliterationNote") : absent),
      uncensored?.affected_tensors || []
    ),
    patchCard(
      t("patches.jaVocab"),
      patch === "ja_vocab_patch" ? "detected" : lastReport ? "clean" : "",
      patch === "ja_vocab_patch" ? addedPatch?.evidence || t("patches.jaVocabNote") : absent,
      patch === "ja_vocab_patch" ? addedPatch?.affected_tensors || [] : []
    ),
    patchCard(
      t("patches.lora"),
      patch === "lora_baked_head" ? "detected" : lastReport ? "clean" : "",
      patch === "lora_baked_head" ? addedPatch?.evidence || t("patches.loraNote") : absent,
      patch === "lora_baked_head" ? addedPatch?.affected_tensors || [] : []
    ),
    patchCard(
      t("patches.template"),
      assessment === "template_anomaly" ? "detected" : templateNotes.length ? "warning" : lastReport ? "clean" : "",
      templateNotes.join("\n") || (assessment === "template_anomaly" ? t("patches.templateNote") : absent),
      []
    ),
  ];
  $("patch-evidence-host").innerHTML = cards.join("");
}

function renderAnalysisStage(data) {
  const stage = data?.analysis_stage || "stage1_sampled";
  const pill = $("analysis-stage-pill");
  const text = $("analysis-stage-text");
  const deepBtn = $("deep-verify-btn");
  if (!pill || !text) return;
  const isFull = stage === "stage2_full";
  pill.classList.remove("stage1", "stage2");
  pill.classList.add(isFull ? "stage2" : "stage1");
  text.textContent = isFull ? t("topbar.stage2Full") : t("topbar.stage1Full");
  if (deepBtn) {
    // 解析レポートが無い（初期表示・比較表示中）ときは Stage 2 の対象が無いので出さない。
    deepBtn.hidden = !data || isFull || data.can_deep_verify === false;
  }
}

// GET /api/jobs/{id} がこの回数続けて失敗したら追跡をやめる。1 回の詰まりで長時間ジョブを見失わない。
const JOB_POLL_INTERVAL_MS = 800;
const JOB_POLL_MAX_FAILURES = 5;
const JOB_ACTIVE_STATUSES = ["queued", "running", "cancelling"];
// 解析レポート／比較結果の表示が入れ替わるたびに進む。Stage 2 完了時に別ファイルの表示を上書きしないための世代。
const viewGeneration = { report: 0, compare: 0 };

function hideJobProgress() {
  const box = $("job-progress");
  if (box) box.hidden = true;
  if (jobPollTimer) {
    clearTimeout(jobPollTimer);
    jobPollTimer = null;
  }
  activeJobId = null;
}

function showJobError(message) {
  $("status").textContent = message;
  $("status").classList.add("error");
}

function setStatus(text, isError = false) {
  const el = $("status");
  if (!el) return;
  el.textContent = text;
  if (isError) el.classList.add("error");
  else el.classList.remove("error");
}

// 失敗応答では成功トーストを出さない。detail があればそれを、無ければ汎用文言を出す。
async function reportFailedResponse(res, fallbackKey = "msg.requestFailed") {
  const body = await readBody(res);
  const message = errorDetail(body, `${t(fallbackKey)} (HTTP ${res.status})`);
  setStatus(message, true);
  toast(message);
}

// Stage 2 開始時の表示世代と対象が今も同じときだけ結果を描画する。
function isSameView(view, startedGeneration, inputIds, expectedPaths) {
  if (viewGeneration[view] !== startedGeneration) return false;
  return inputIds.every((id, index) => ($(id)?.value || "").trim() === expectedPaths[index]);
}

function showWorkLine(which, pct, name) {
  const box = $("job-progress");
  const line = $(which === 1 ? "job-progress-s1" : "job-progress-s2");
  const fill = $(which === 1 ? "job-progress-s1-fill" : "job-progress-fill");
  const pctEl = $(which === 1 ? "job-progress-s1-pct" : "job-progress-pct");
  const nameEl = $(which === 1 ? "job-progress-s1-label" : "job-progress-label");
  if (!box || !line || !fill || !pctEl || !nameEl) return;
  box.hidden = false;
  line.hidden = false;
  const shown = pct == null || Number.isNaN(Number(pct)) ? null : Math.min(100, Math.max(0, Number(pct)));
  pctEl.textContent = shown == null ? "—" : `${Math.round(shown)}%`;
  fill.style.width = `${shown == null ? 35 : shown}%`;
  fill.classList.toggle("indeterminate", shown == null);
  nameEl.textContent = name || t("common.running");
}

function showJobProgress(pct, label) {
  showWorkLine(2, pct, label);
}

async function pollJob(jobId, onDone) {
  if (jobPollTimer) {
    clearTimeout(jobPollTimer);
    jobPollTimer = null;
  }
  activeJobId = jobId;
  showWorkLine(2, 0, t("job.stage2Work"));
  let failures = 0;
  let statusBeforeRetry = null;

  // true で追跡終了。通信失敗は JOB_POLL_MAX_FAILURES 回まで再試行し、描画失敗とは分けて扱う。
  const tick = async () => {
    let res = null;
    let body = {};
    try {
      res = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      body = await readBody(res);
    } catch (err) {
      res = null;
    }
    if (activeJobId !== jobId) return true;
    if (res && res.status === 404) {
      hideJobProgress();
      showJobError(t("job.notFound"));
      return true;
    }
    if (!res || !res.ok) {
      failures += 1;
      if (failures >= JOB_POLL_MAX_FAILURES) {
        hideJobProgress();
        showJobError(res ? errorDetail(body, t("job.fetchFailed")) : t("job.pollError"));
        return true;
      }
      if (statusBeforeRetry === null) statusBeforeRetry = $("status").textContent;
      $("status").textContent = t("job.retrying", { n: failures, max: JOB_POLL_MAX_FAILURES });
      return false;
    }
    if (statusBeforeRetry !== null) {
      $("status").textContent = statusBeforeRetry;
      statusBeforeRetry = null;
    }
    failures = 0;
    const workName = body.current_label || t("job.stage2Work");
    showJobProgress(body.progress_pct || 0, workName);
    if (body.status === "completed" && body.result) {
      hideJobProgress();
      try {
        onDone(body.result);
      } catch (err) {
        console.error("Stage 2 result render failed", err);
        showJobError(t("job.renderFailed"));
      }
      return true;
    }
    if (body.status === "failed") {
      hideJobProgress();
      showJobError(body.error || t("job.failed"));
      return true;
    }
    if (body.status === "cancelled") {
      hideJobProgress();
      $("status").textContent = t("job.cancelled");
      return true;
    }
    return false;
  };

  // setInterval だと応答が 800ms を超えたとき要求が積み重なる。終わってから次を予約する。
  const loop = async () => {
    jobPollTimer = null;
    if (activeJobId !== jobId) return;
    const finished = await tick();
    if (!finished && activeJobId === jobId) {
      jobPollTimer = setTimeout(loop, JOB_POLL_INTERVAL_MS);
    }
  };
  await loop();
}

function finishDeepAnalyze(result, startedGeneration, targetPath) {
  if (!isSameView("report", startedGeneration, ["path-input"], [targetPath])) {
    $("status").textContent = t("job.stage2Done") + " " + t("job.staleResult");
    loadHistoryList();
    return;
  }
  $("status").textContent = t("job.stage2Done");
  renderReport(result);
}

function finishDeepCompare(result, startedGeneration, pathA, pathB) {
  if (!isSameView("compare", startedGeneration, ["compare-path-a", "compare-path-b"], [pathA, pathB])) {
    $("status").textContent = t("job.staleResult");
    loadHistoryList();
    return;
  }
  $("status").textContent = t("job.stage2CmpDone", { pct: ntext(result.similarity_pct, 1) });
  comparePending = false;
  lastCompareResult = result;
  renderCompare(result);
}

// 画面の再読込でジョブ ID を失っても、実行中の Stage 2 へ戻れるようにする。
async function resumeActiveJob() {
  try {
    const res = await apiFetch("/api/jobs");
    if (!res.ok || activeJobId) return;
    const body = await readBody(res);
    const job = (body.jobs || []).find((item) => JOB_ACTIVE_STATUSES.includes(item.status));
    if (!job || activeJobId) return;
    const targets = job.target_paths || [];
    $("status").textContent = t("job.resumed");
    if (job.kind === "deep_compare" && targets.length === 2) {
      $("compare-path-a").value = targets[0];
      $("compare-path-b").value = targets[1];
      const generation = viewGeneration.compare;
      await pollJob(job.job_id, (result) => finishDeepCompare(result, generation, targets[0], targets[1]));
      return;
    }
    if (targets.length >= 1) {
      $("path-input").value = targets[0];
      const generation = viewGeneration.report;
      await pollJob(job.job_id, (result) => finishDeepAnalyze(result, generation, targets[0]));
    }
  } catch (err) {
    console.warn("Stage 2 job resume skipped", err);
  }
}

async function launchDeepAnalyze(path) {
  const res = await apiFetch("/api/jobs/deep-analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  const body = await readBody(res);
  if (!res.ok) {
    showWorkLine(2, 0, errorDetail(body, res.statusText));
    $("status").textContent = errorDetail(body, res.statusText);
    $("status").classList.add("error");
    return;
  }
  const generation = viewGeneration.report;
  await pollJob(body.job_id, (result) => finishDeepAnalyze(result, generation, path));
}

async function startDeepAnalyze() {
  const path = $("path-input").value.trim();
  if (!path || requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  $("job-progress-s1").hidden = true;
  try {
    await launchDeepAnalyze(path);
  } catch (err) {
    $("status").textContent = t("job.stage2Error");
    $("status").classList.add("error");
  } finally {
    setBusy(false);
  }
}

async function launchDeepCompare(pathA, pathB) {
  const res = await apiFetch("/api/jobs/deep-compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path_a: pathA, path_b: pathB }),
  });
  const body = await readBody(res);
  if (!res.ok) {
    showWorkLine(2, 0, errorDetail(body, res.statusText));
    $("status").textContent = errorDetail(body, res.statusText);
    $("status").classList.add("error");
    return;
  }
  const generation = viewGeneration.compare;
  await pollJob(body.job_id, (result) => finishDeepCompare(result, generation, pathA, pathB));
}

async function startDeepCompare() {
  const pathA = $("compare-path-a").value.trim();
  const pathB = $("compare-path-b").value.trim();
  if (!pathA || !pathB || requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  $("job-progress-s1").hidden = true;
  try {
    await launchDeepCompare(pathA, pathB);
  } catch (err) {
    $("status").textContent = t("job.stage2CmpError");
    $("status").classList.add("error");
  } finally {
    setBusy(false);
  }
}

function renderMeta() {
  const meta = lastReport?.metadata;
  if (!meta) {
    $("meta-body").textContent = t("sidebar.metaHint");
    return;
  }
  const lines = [];
  const shard = lastReport?.shard_info;
  if (shard?.split_count > 1) {
    lines.push(t("meta.shards", { n: shard.split_count }));
    lines.push(t("meta.combinedSize", { gb: (shard.combined_bytes / (1024 ** 3)).toFixed(2) }));
  }
  [
    ["architecture", t("meta.arch")],
    ["tensor_count", t("meta.tensors")],
    ["size_gb", t("meta.sizeGb")],
    ["shards", t("meta.shardLabel")],
    ["bpw", "BPW"],
  ].forEach(([key, label]) => {
    if (meta[key] != null && meta[key] !== "") lines.push(`${label}: ${meta[key]}`);
  });
  if (meta.quant_hist && typeof meta.quant_hist === "object") {
    const hist = Object.entries(meta.quant_hist)
      .map(([key, value]) => `${key}=${typeof value === "object" ? JSON.stringify(value) : value}`)
      .join(", ");
    if (hist) lines.push(t("meta.quant", { hist }));
  }
  const known = new Set(["architecture", "tensor_count", "size_gb", "shards", "bpw", "quant_hist"]);
  Object.entries(meta).forEach(([key, value]) => {
    if (known.has(key) || value == null || typeof value === "object") return;
    lines.push(`${key}: ${value}`);
  });
  const sha = lastReport?.file_guard?.before_sha256;
  if (sha) lines.push(`SHA-256: ${sha}`);
  $("meta-body").textContent = lines.join("\n") || t("sidebar.metaEmpty");
}

function renderDrawerDetail(block) {
  $("drawer-block-title").textContent = t("drawer.selected", { name: block.label });
  const status = ["clean", "modified", "warning"].includes(block.status) ? block.status : "clean";
  const previews = (block.tensors_preview || []).map((name) => `<li class="mono">${escHtml(name)}</li>`).join("") || `<li class="muted">—</li>`;
  $("drawer-block-body").innerHTML = `<div class="spec-grid">
      <div class="spec-item"><span class="k">${escHtml(t("drawer.category"))}</span><span class="v">${escHtml(block.category || "—")}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("drawer.layerRange"))}</span><span class="v">${escHtml(block.layer_range || "—")}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("meta.tensors"))}</span><span class="v">${escHtml(ntext(block.tensor_count))}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("schematic.quant"))}</span><span class="v">${escHtml(block.quant_summary || "—")}</span></div>
      <div class="spec-item"><span class="k">${escHtml(t("schematic.status"))}</span><span class="v"><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></span></div>
    </div>
    <p>${escMultiline(block.summary || "—")}</p>
    <div class="muted">${escHtml(t("drawer.preview"))}</div>
    <ul>${previews}</ul>`;
}

function renderDrawerEvidence(block) {
  const notes = lastReport?.notes || [];
  const noteHtml = notes.length ? `<ul>${notes.map((note) => `<li>${escHtml(note)}</li>`).join("")}</ul>` : `<p class="muted">${escHtml(t("drawer.notesEmpty"))}</p>`;
  const samples = lastReport?.tensors_sample || [];
  const rows = samples.length
    ? samples
        .map((row) => `<tr><td class="mono">${escHtml(row.name || "")}</td><td class="mono">${escHtml(row.type || row.dtype || "")}</td><td class="mono">${escHtml(row.blake2b || "—")}</td></tr>`)
        .join("")
    : `<tr><td colspan="3" class="muted">${escHtml(t("drawer.hashSampleEmpty"))}</td></tr>`;
  $("drawer-evidence-body").innerHTML = `<p>${escMultiline(block.evidence || "—")}</p>
    <h3 class="muted">tensors_sample</h3>
    <div class="table-wrap"><table class="dna-table"><thead><tr><th>name</th><th>type</th><th>blake2b</th></tr></thead><tbody>${rows}</tbody></table></div>
    <h3 class="muted">${escHtml(t("drawer.notes"))}</h3>${noteHtml}`;
}

function lineageSummaryHtml(lineage) {
  if (!lineage) return `<p class="muted">${escHtml(t("drawer.unanalyzed"))}</p>`;
  const rows = (lineage.top_candidates || []).slice(0, 5).map((candidate) => {
    const pct = clampPct(candidate.similarity_pct);
    return `<div class="score-row"><div><span>${escHtml(candidate.model_id)}</span><span>${escHtml(ntext(candidate.similarity_pct, 1))}%</span></div><div class="bar-track"><span class="bar-fill" style="width:${pct.toFixed(1)}%;background:#00d4ff"></span></div></div>`;
  }).join("");
  return `<p><strong>${escHtml(primaryText(lineage))}</strong></p><p class="muted">${escHtml(lineage.method_summary || "")}</p>${rows}`;
}

function secStatusRows(sec) {
  return SEC_CATS.map((cat) => {
    const finding = findingByCategory(sec, cat.category);
    const status = finding?.status || sec?.[cat.statusKey] || "";
    return `<div class="kv"><span>${escHtml(t(cat.titleKey))}</span><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></div>`;
  }).join("");
}

function formatNeighbor(item) {
  if (item == null || typeof item !== "object") return escHtml(item);
  return Object.entries(item)
    .map(([key, value]) => {
      let shown = "";
      if (value != null && typeof value === "object") {
        try {
          shown = JSON.stringify(value);
        } catch (err) {
          shown = "";
        }
      } else {
        shown = String(value ?? "");
      }
      return `<div class="kv"><span>${escHtml(key)}</span><span class="mono">${escHtml(shown)}</span></div>`;
    })
    .join("");
}

function thetaDisplayLabel(c2) {
  if (diagnoseState === "loading") return t("theta.checking");
  if (diagnoseState === "error") return t("theta.error");
  if (c2?.available || c2?.runtime_state === "running") {
    return t("theta.active", { ver: c2.model_version || "1B" });
  }
  if (c2?.runtime_state === "incomplete") return t("theta.incomplete");
  return t("theta.missing");
}

function renderThetaStatusBadge() {
  const c2 = diagnoseReport?.gates?.C2 || {};
  const state = diagnoseState === "error"
    ? "missing"
    : ["running", "staged_no_runtime", "incomplete", "missing"].includes(c2.runtime_state)
      ? c2.runtime_state
      : c2.available
        ? "running"
        : "missing";
  const label = thetaDisplayLabel(c2);
  const tip = c2.reason || (c2.models_dir ? t("theta.tipDir", { dir: c2.models_dir }) : t("theta.tip"));
  for (const [pillId, textId] of [
    ["theta-status-pill", "theta-status-text"],
    ["sidebar-theta-pill", "sidebar-theta-text"],
  ]) {
    const pill = $(pillId);
    const text = $(textId);
    if (!pill || !text) continue;
    pill.classList.remove("running", "staged_no_runtime", "incomplete", "missing");
    pill.classList.add(state);
    pill.title = tip;
    text.textContent = label;
  }
}

function renderTheta() {
  renderThetaStatusBadge();
  const theta = lastReport?.theta;
  const c2 = diagnoseReport?.gates?.C2 || {};
  const reason = theta?.reason || c2.reason || "";
  const modelVer = c2.model_version || t("theta.uninstalled");
  const neighbors = Array.isArray(theta?.neighbors) ? theta.neighbors.slice(0, 8) : [];
  const neighborHtml = neighbors.length
    ? neighbors.map((item) => `<div class="spec-item">${formatNeighbor(item)}</div>`).join("")
    : `<p class="muted">${escHtml(t("theta.noNeighbors"))}</p>`;
  const baseLabel = thetaDisplayLabel(c2);
  const statusDetail = theta?.status ? `${baseLabel}${t("theta.analysisSuffix", { status: theta.status })}` : baseLabel;
  const canRunStage2 = theta?.status === "ready" && lastReport && $("path-input")?.value?.trim();
  const stage2Action = canRunStage2
    ? `<div class="theta-stage2-action"><button type="button" class="btn-primary small" id="theta-run-stage2-btn">${escHtml(t("theta.runStage2"))}</button></div>`
    : "";
  const samplingLine = formatThetaSamplingLine(theta);
  const samplingHtml = samplingLine
    ? `<div class="kv"><span>${escHtml(t("theta.sampling"))}</span><span class="mono">${escHtml(samplingLine)}</span></div>
       <p class="muted small">${escHtml(t("theta.samplingNote"))}</p>`
    : `<p class="muted small">${escHtml(t("theta.samplingMissing"))}</p>`;
  $("theta-body").innerHTML = `<div class="kv"><span>${escHtml(t("theta.model"))}</span><span>${escHtml(modelVer)}</span></div>
    <div class="kv"><span>${escHtml(t("theta.state"))}</span><span>${escHtml(statusDetail)}</span></div>
    <div class="kv"><span>${escHtml(t("theta.reason"))}</span><span>${escHtml(reason || "—")}</span></div>
    ${samplingHtml}
    <div class="muted">neighbors</div>${neighborHtml}${stage2Action}`;
  const stage2Btn = $("theta-run-stage2-btn");
  if (stage2Btn) stage2Btn.addEventListener("click", () => startDeepAnalyze());
}

function gateCard(id, gate) {
  const info = gate || {};
  const ok = info.available === true;
  const reason = info.reason ? escHtml(info.reason) : ok ? "available" : "unavailable";
  let checks = "";
  if (info.checks && typeof info.checks === "object") {
    checks = `<ul class="check-list">${Object.entries(info.checks)
      .map(([key, value]) => `<li>${escHtml(key)}: ${escHtml(typeof value === "boolean" ? (value ? "yes" : "no") : value)}</li>`)
      .join("")}</ul>`;
  }
  return `<div class="gate-row"><strong>${escHtml(id)}</strong><span class="sec-pill ${ok ? "clean" : "warning"}">${ok ? t("gate.ok") : t("gate.stop")}</span><span class="muted">${reason}</span>${checks}</div>`;
}

function fillGates(host) {
  if (diagnoseState === "error") {
    host.innerHTML = `<p class="muted">${escHtml(t("overview.gatesError"))}</p>`;
    return;
  }
  if (diagnoseState !== "ready" || !diagnoseReport?.gates) {
    host.innerHTML = `<p class="muted">${escHtml(t("overview.gatesHint"))}</p>`;
    return;
  }
  host.innerHTML = ["C1", "C2", "C3"].map((id) => gateCard(id, diagnoseReport.gates[id])).join("");
}

function renderDrawer() {
  const block = selectedBlock();
  renderDrawerDetail(block);
  renderDrawerEvidence(block);
  $("drawer-lineage-body").innerHTML = lineageSummaryHtml(lastReport?.dna_lineage);
  $("drawer-sec-body").innerHTML = secStatusRows(lastReport?.security_inspection);
  $("drawer-guard-body").innerHTML = guardHtml(lastReport?.file_guard, lastReport?.security_inspection);
  renderAxes(lastReport?.axes);
  renderTheta();
  fillGates($("drawer-gates"));
}

function updateExportButtons() {
  const has = Boolean(lastReport || lastCompareResult);
  const jsonBtn = $("btn-export-json");
  const htmlBtn = $("btn-export-html");
  if (jsonBtn) jsonBtn.disabled = !has;
  if (htmlBtn) htmlBtn.disabled = !has;
}

function downloadBlob(text, filename, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

async function exportReportJson() {
  if (lastReport) {
    downloadBlob(JSON.stringify(lastReport, null, 2), `${lastLabel || "analysis"}.json`, "application/json");
    return;
  }
  if (lastCompareResult) {
    downloadBlob(JSON.stringify(lastCompareResult, null, 2), "compare.json", "application/json");
  }
}

async function exportReportHtml() {
  const kind = lastReport ? "analyze" : lastCompareResult ? "compare" : "";
  const payload = lastReport || lastCompareResult;
  if (!kind || !payload) return;
  const res = await apiFetch("/api/export/html", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, payload }),
  });
  const body = await readBody(res);
  if (!res.ok) {
    toast(errorDetail(body, t("overview.exportHtmlError")));
    return;
  }
  downloadBlob(body.html || "", `${lastLabel || "report"}.html`, "text/html;charset=utf-8");
}

async function loadHistoryList() {
  const list = $("history-list");
  if (!list) return;
  try {
    const res = await apiFetch("/api/history");
    const body = await readBody(res);
    const entries = body.entries || [];
    if (!entries.length) {
      list.innerHTML = `<li class="muted">${escHtml(t("overview.historyEmpty"))}</li>`;
      return;
    }
    list.innerHTML = entries
      .slice(0, 20)
      .map(
        (e) => `<li class="history-item">
      <button type="button" class="btn-ghost small" data-restore-history="${escHtml(e.entry_id)}">${escHtml(e.label || e.kind)}</button>
      <span class="muted">${escHtml(e.created_at || "")}</span>
      <button type="button" class="btn-ghost small" data-del-history="${escHtml(e.entry_id)}">${escHtml(t("common.delete"))}</button>
    </li>`
      )
      .join("");
  } catch (err) {
    list.innerHTML = `<li class="muted">${escHtml(t("overview.historyError"))}</li>`;
  }
}

async function restoreHistoryEntry(entryId) {
  const res = await apiFetch(`/api/history/${encodeURIComponent(entryId)}`);
  const entry = await readBody(res);
  if (!res.ok) {
    toast(errorDetail(entry, t("overview.historyLoadError")));
    return;
  }
  if (entry.kind === "analyze" && entry.result) {
    if (entry.path) $("path-input").value = entry.path;
    lastCompareResult = null;
    renderReport(entry.result, entry.label);
  } else if (entry.kind === "compare" && entry.result) {
    if (entry.path_a) $("compare-path-a").value = entry.path_a;
    if (entry.path_b) $("compare-path-b").value = entry.path_b;
    lastReport = null;
    lastCompareResult = entry.result;
    renderCompare(entry.result);
    renderAnalysisStage(null);
  }
  updateExportButtons();
  toast(t("overview.historyRestored"));
  setView(0);
}

function renderReport(data, labelOverride) {
  viewGeneration.report += 1;
  lastReport = data;
  lastCompareResult = null;
  const fromPath = ($("path-input").value || "").split(/[/\\]/).pop();
  lastLabel = labelOverride || fromPath || "model";
  selectedExpertKey = "";
  expertLayer = "all";
  expertGenre = "all";
  focusNotableBlock();
  $("copy-hash").disabled = !data.file_guard?.before_sha256;
  $("status").classList.remove("error");
  renderOverview();
  renderArchitecture();
  renderDna();
  renderSecurity();
  renderExperts();
  renderLayers();
  renderPatches();
  renderMeta();
  renderAnalysisStage(data);
  renderDrawer();
  updateCrumb();
  applyViewVisibility();
  updateExportButtons();
  loadHistoryList();
}

async function readBody(res) {
  try {
    return await res.json();
  } catch (err) {
    return {};
  }
}

function errorDetail(payload, fallback) {
  const detail = payload?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => (item && item.msg) || String(item)).join("; ");
  }
  return fallback || t("msg.requestFailed");
}

async function analyze() {
  const path = $("path-input").value.trim();
  if (!path) {
    $("status").textContent = t("analyze.needPath");
    $("status").classList.add("error");
    return;
  }
  if (requestBusy) return;
  setBusy(true);
  if (window.ModelGenomeSchematic) window.ModelGenomeSchematic.setLoading(true);
  $("status").classList.remove("error");
  $("status").textContent = t("analyze.running");
  showWorkLine(1, null, t("job.stage1Work"));
  const stage2 = launchDeepAnalyze(path);
  try {
    const res = await apiFetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      $("status").textContent = errorDetail(body, res.statusText);
      $("status").classList.add("error");
    } else {
      showWorkLine(1, 100, t("job.stage1Work"));
      $("status").textContent = `job: ${body.job?.status || "?"}`;
      if (window.ModelGenomeSchematic) window.ModelGenomeSchematic.setLoading(false);
      renderReport(body);
    }
  } catch (err) {
    $("status").textContent = t("analyze.reqError");
    $("status").classList.add("error");
  } finally {
    setBusy(false);
    if (window.ModelGenomeSchematic) window.ModelGenomeSchematic.setLoading(false);
  }
  try {
    await stage2;
  } catch (err) {
    $("status").textContent = t("job.stage2Error");
    $("status").classList.add("error");
  }
}

async function runCompare() {
  const pathA = $("compare-path-a").value.trim();
  const pathB = $("compare-path-b").value.trim();
  if (!pathA || !pathB) {
    $("status").textContent = t("compare.needPaths");
    $("status").classList.add("error");
    return;
  }
  if (requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  $("status").textContent = t("compare.running");
  comparePending = true;
  if (lastCompareResult) {
    renderCompare(lastCompareResult, { labelPrevious: true, pending: true });
  } else {
    $("compare-result").innerHTML = compareResultBanners({ pending: true });
  }
  showWorkLine(1, null, t("job.stage1Work"));
  const stage2 = launchDeepCompare(pathA, pathB);
  try {
    const res = await apiFetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path_a: pathA, path_b: pathB }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      comparePending = false;
      const message = errorDetail(body, res.statusText);
      $("status").textContent = message;
      $("status").classList.add("error");
      if (lastCompareResult) {
        renderCompare(lastCompareResult, { labelPrevious: true, errorMessage: message });
      } else {
        $("compare-result").innerHTML = compareResultBanners({ errorMessage: message });
      }
    } else {
      comparePending = false;
      showWorkLine(1, 100, t("job.stage1Work"));
      $("status").textContent = t("compare.done", { pct: ntext(body.similarity_pct, 1) });
      lastReport = null;
      lastCompareResult = body;
      renderCompare(body);
      renderAnalysisStage(null);
      updateExportButtons();
      loadHistoryList();
      toast(t("compare.doneToast"));
    }
  } catch (err) {
    comparePending = false;
    $("status").textContent = t("compare.reqError");
    $("status").classList.add("error");
    if (lastCompareResult) {
      renderCompare(lastCompareResult, { labelPrevious: true, errorMessage: t("compare.reqError") });
    }
  } finally {
    setBusy(false);
  }
  try {
    await stage2;
  } catch (err) {
    comparePending = false;
    $("status").textContent = t("job.stage2CmpError");
    $("status").classList.add("error");
    if (lastCompareResult) {
      renderCompare(lastCompareResult, { labelPrevious: true, errorMessage: t("job.stage2CmpError") });
    }
  }
}

async function copyText(text, okMessage) {
  try {
    if (!navigator.clipboard) throw new Error("clipboard unavailable");
    await navigator.clipboard.writeText(text);
    toast(okMessage);
  } catch (err) {
    toast(t("common.copyFailed"));
  }
}

async function loadVersion() {
  try {
    const res = await apiFetch("/api/version");
    if (!res.ok) return;
    const body = await readBody(res);
    const raw = String(body.version ?? "");
    if (!raw) return;
    $("app-version").textContent = raw.startsWith("v") ? raw : `v${raw}`;
  } catch (err) {
    // サーバ未起動でも静的画面は開ける。版のプレースホルダを残す。
  }
}

function fileNameFromPath(path) {
  const parts = String(path || "").split(/[/\\]/);
  return parts[parts.length - 1] || String(path || "");
}

function lockFilePick(on) {
  $("pick-file-btn").disabled = on;
  $("analyze-btn").disabled = on;
  $("compare-btn").disabled = on;
  $("compare-pick-a").disabled = on;
  $("compare-pick-b").disabled = on;
}

async function postPickFile(initialDir, title) {
  const res = await apiFetch("/api/pick-file", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      initial_dir: initialDir || null,
      title,
    }),
  });
  const body = await readBody(res);
  if (!res.ok) {
    throw new Error(errorDetail(body, t("analyze.pickFailed")));
  }
  return body;
}

// OS ダイアログは戻るまで UI が止まる。キャンセルは直前の状態へ戻し、失敗だけエラーにする。
async function openModelFileDialog(input, title) {
  if (requestBusy || filePickBusy) return null;
  filePickBusy = true;
  const status = $("status");
  const previousText = status.textContent;
  const hadError = status.classList.contains("error");
  lockFilePick(true);
  status.classList.remove("error");
  status.textContent = t("analyze.pickOpening");
  try {
    const typed = input.value.trim();
    const data = await postPickFile(typed || lastPickedPath || null, title);
    const path = !data.cancelled && typeof data.path === "string" ? data.path : "";
    if (!path) {
      status.textContent = previousText;
      status.classList.toggle("error", hadError);
      return null;
    }
    input.value = path;
    lastPickedPath = path;
    return path;
  } catch (err) {
    const message = err instanceof Error && err.message ? err.message : t("analyze.pickFailed");
    status.textContent = message;
    status.classList.add("error");
    return null;
  } finally {
    filePickBusy = false;
    if (!requestBusy) lockFilePick(false);
  }
}

function showPickedForAnalyze(path) {
  $("status").classList.remove("error");
  $("status").textContent = t("analyze.pickedReady", { name: fileNameFromPath(path) });
}

async function pickAnalyzeTarget() {
  const path = await openModelFileDialog($("path-input"), t("analyze.pickTitle"));
  if (!path) return;
  showPickedForAnalyze(path);
}

// パスが空のときは選んだ直後に解析まで進める。入力済みならダイアログを挟まない。
async function startAnalyze() {
  if (requestBusy || filePickBusy) return;
  if ($("path-input").value.trim()) {
    await analyze();
    return;
  }
  const path = await openModelFileDialog($("path-input"), t("analyze.pickTitle"));
  if (!path) return;
  await analyze();
}

async function pickComparePath(inputId, title) {
  const path = await openModelFileDialog($(inputId), title);
  if (!path) return;
  $("status").classList.remove("error");
  $("status").textContent = t("analyze.picked", { name: fileNameFromPath(path) });
}

async function loadDiagnose() {
  try {
    const res = await apiFetch("/api/diagnose");
    if (!res.ok) throw new Error("diagnose failed");
    diagnoseReport = await readBody(res);
    diagnoseState = "ready";
  } catch (err) {
    diagnoseState = "error";
  }
  fillGates($("overview-gates"));
  fillGates($("drawer-gates"));
  renderTheta();
}

function initChrome() {
  $("analyze-btn").addEventListener("click", () => {
    startAnalyze();
  });
  $("pick-file-btn").addEventListener("click", () => {
    pickAnalyzeTarget();
  });
  const enrollBtn = $("btn-enroll-current");
  if (enrollBtn) enrollBtn.addEventListener("click", () => enrollCurrentModel());
  const refreshRefsBtn = $("btn-refresh-references");
  if (refreshRefsBtn) refreshRefsBtn.addEventListener("click", () => loadUserReferences());
  const exportJsonBtn = $("btn-export-json");
  if (exportJsonBtn) exportJsonBtn.addEventListener("click", () => exportReportJson());
  const exportHtmlBtn = $("btn-export-html");
  if (exportHtmlBtn) exportHtmlBtn.addEventListener("click", () => exportReportHtml());
  const refreshHistBtn = $("btn-refresh-history");
  if (refreshHistBtn) refreshHistBtn.addEventListener("click", () => loadHistoryList());
  const histList = $("history-list");
  if (histList) {
    histList.addEventListener("click", async (ev) => {
      const restore = ev.target.closest("[data-restore-history]");
      if (restore) {
        await restoreHistoryEntry(restore.dataset.restoreHistory || "");
        return;
      }
      const del = ev.target.closest("[data-del-history]");
      if (!del) return;
      const entryId = del.dataset.delHistory || "";
      try {
        const res = await apiFetch(`/api/history/${encodeURIComponent(entryId)}`, { method: "DELETE" });
        if (!res.ok) {
          await reportFailedResponse(res);
        } else {
          toast(t("overview.historyDeleted"));
        }
      } catch {
        setStatus(t("msg.requestFailed"), true);
        toast(t("msg.requestFailed"));
      }
      await loadHistoryList();
    });
  }
  const refBody = $("references-user-body");
  if (refBody) {
    refBody.addEventListener("click", async (ev) => {
      const btn = ev.target.closest("[data-del-ref]");
      if (!btn) return;
      const modelId = decodeURIComponent(btn.dataset.delRef || "");
      if (!modelId || !window.confirm(t("dna.deleteConfirm", { id: modelId }))) return;
      try {
        const res = await apiFetch(`/api/references/${encodeURIComponent(modelId)}`, { method: "DELETE" });
        if (!res.ok) {
          await reportFailedResponse(res);
        } else {
          toast(t("common.deleted"));
        }
      } catch {
        setStatus(t("msg.requestFailed"), true);
        toast(t("msg.requestFailed"));
      }
      await loadUserReferences();
    });
  }
  const deepVerifyBtn = $("deep-verify-btn");
  if (deepVerifyBtn) deepVerifyBtn.addEventListener("click", () => startDeepAnalyze());
  const jobCancelBtn = $("job-cancel-btn");
  if (jobCancelBtn) {
    jobCancelBtn.addEventListener("click", async () => {
      if (!activeJobId) return;
      // 追跡は続ける。スレッドが抜けて status=cancelled になるまで次の Stage 2 は 409 になるため。
      try {
        await apiFetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST" });
        $("status").textContent = t("job.cancelSent");
      } catch (err) {
        showJobError(t("job.pollError"));
      }
    });
  }
  const deepCompareBtn = $("deep-compare-btn");
  if (deepCompareBtn) deepCompareBtn.addEventListener("click", () => startDeepCompare());
  $("open-sec-btn").addEventListener("click", () => setView(3));
  for (const id of ["theta-status-pill", "sidebar-theta-pill"]) {
    $(id).addEventListener("click", () => {
      const c2 = diagnoseReport?.gates?.C2;
      if (c2?.runtime_state === "missing" || c2?.runtime_state === "incomplete") {
        openSettings();
        return;
      }
      setDrawerTab("lineage");
      toast(thetaDisplayLabel(c2));
    });
  }
  const openSettingsBtn = $("open-settings-btn");
  if (openSettingsBtn) openSettingsBtn.addEventListener("click", () => openSettings());
  const thetaList = $("theta-model-list");
  if (thetaList) {
    thetaList.addEventListener("click", async (ev) => {
      const dl = ev.target.closest(".theta-dl-btn");
      const use = ev.target.closest(".theta-use-btn");
      const del = ev.target.closest(".theta-del-btn");
      if (dl) await startThetaDownload(dl.dataset.variant);
      if (use) {
        try {
          const res = await apiFetch("/api/settings/theta/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ variant_id: use.dataset.variant }),
          });
          if (!res.ok) {
            await reportFailedResponse(res);
          } else {
            toast(t("settings.activated", { id: use.dataset.variant }));
          }
        } catch {
          setStatus(t("msg.requestFailed"), true);
          toast(t("msg.requestFailed"));
        }
        await loadThetaSettings();
      }
      if (del) {
        if (!window.confirm(t("settings.deleteConfirm", { id: del.dataset.variant }))) return;
        try {
          const res = await apiFetch(`/api/settings/theta/${encodeURIComponent(del.dataset.variant)}`, {
            method: "DELETE",
          });
          if (!res.ok) {
            await reportFailedResponse(res);
          } else {
            toast(t("common.deleted"));
          }
        } catch {
          setStatus(t("msg.requestFailed"), true);
          toast(t("msg.requestFailed"));
        }
        await loadThetaSettings();
      }
    });
  }
  const thetaDlCancel = $("theta-dl-cancel-btn");
  if (thetaDlCancel) {
    thetaDlCancel.addEventListener("click", async () => {
      if (!thetaDownloadJobId) return;
      await apiFetch(`/api/settings/theta/download/${encodeURIComponent(thetaDownloadJobId)}/cancel`, {
        method: "POST",
      });
      toast(t("job.cancelSent"));
    });
  }
  $("btn-open-dna").addEventListener("click", () => setView(2));
  $("theme-btn").addEventListener("click", () => {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  });
  let scale = 1;
  $("font-up").addEventListener("click", () => {
    scale = Math.min(1.4, scale + 0.05);
    document.documentElement.style.setProperty("--font-scale", String(scale));
  });
  $("font-down").addEventListener("click", () => {
    scale = Math.max(0.85, scale - 0.05);
    document.documentElement.style.setProperty("--font-scale", String(scale));
  });
  $("sidebar-toggle").addEventListener("click", () => {
    const layout = $("layout");
    const collapsed = layout.classList.toggle("collapsed");
    $("sidebar-toggle").textContent = collapsed ? "▶" : "▼";
    $("sidebar-toggle").setAttribute("aria-expanded", collapsed ? "false" : "true");
  });
  $("copy-hash").addEventListener("click", () => {
    const sha = lastReport?.file_guard?.before_sha256;
    if (!sha) return;
    copyText(sha, t("common.hashCopied"));
  });
  $("flow-canvas").addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-block-id]");
    if (!button) return;
    selectedBlockId = BLOCK_IDS.includes(button.dataset.blockId) ? button.dataset.blockId : "blocks";
    renderArchitecture();
    renderDrawer();
  });
  $("security-findings-host").addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-jump-block]");
    if (!button) return;
    openBlockDetail(button.dataset.jumpBlock);
  });
  $("drawer-tabs").addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-tab]");
    if (!button) return;
    if (!["detail", "evidence", "lineage"].includes(button.dataset.tab)) return;
    setDrawerTab(button.dataset.tab);
  });
  $("exp-layer-sel").addEventListener("change", () => {
    expertLayer = $("exp-layer-sel").value || "all";
    renderExperts();
  });
  $("exp-mode-tabs").addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-mode]");
    if (!button || !EXPERT_MODES.includes(button.dataset.mode)) return;
    expertMode = button.dataset.mode;
    renderExperts();
  });
  // チップは 6 個だけ。選択中をもう一度押すと全ジャンルに戻す。
  $("exp-genre-chips").addEventListener("click", (ev) => {
    const button = ev.target.closest(".genre-chip");
    if (!button) return;
    expertGenre = expertGenre === button.dataset.genre ? "all" : button.dataset.genre;
    renderExperts();
  });
  $("expert-full-grid").addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-expert-key]");
    if (!button) return;
    selectedExpertKey = button.dataset.expertKey;
    const selected = currentExpert();
    selectedExpertKey = selected ? expertKey(selected) : "";
    renderExpertGrid(orderedExperts(lastReport?.experts || []), selectedExpertKey);
    renderExpertMini(selectedExpertKey);
    renderExpertDetail(selected);
  });
  $("expert-preview").addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-expert-key]");
    if (!button) return;
    focusExpert(button.dataset.expertKey);
  });
  $("btn-exp-block").addEventListener("click", () => {
    const cell = currentExpert();
    if (!cell) return;
    openBlockDetail(cell.block_id || "blocks");
  });
  $("btn-exp-copy").addEventListener("click", () => {
    const cell = currentExpert();
    if (!cell) return;
    copyText(JSON.stringify(cell, null, 2), t("common.expertJsonCopied"));
  });
  $("compare-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    runCompare();
  });
  $("compare-pick-a").addEventListener("click", () => {
    pickComparePath("compare-path-a", t("compare.pickA"));
  });
  $("compare-pick-b").addEventListener("click", () => {
    pickComparePath("compare-path-b", t("compare.pickB"));
  });
  $("shutdown-btn").addEventListener("click", () => {
    $("shutdown-confirm").hidden = false;
  });
  $("shutdown-no").addEventListener("click", () => {
    $("shutdown-confirm").hidden = true;
  });
  $("shutdown-yes").addEventListener("click", async () => {
    $("shutdown-yes").disabled = true;
    $("shutdown-no").disabled = true;
    $("shutdown-btn").disabled = true;
    setStatus(t("shutdown.progress"), false);
    try {
      const res = await apiFetch("/api/shutdown", { method: "POST" });
      if (!res.ok) {
        // 停止要求が拒否されたらサーバは動いたまま。終了済みと表示せず、再操作できるよう戻す。
        $("shutdown-yes").disabled = false;
        $("shutdown-no").disabled = false;
        $("shutdown-btn").disabled = false;
        await reportFailedResponse(res);
        return;
      }
    } catch {
      // 応答直前に終了した場合も正常扱いとする。
    }
    $("shutdown-confirm").hidden = true;
    setStatus(t("shutdown.done"), false);
    toast(t("shutdown.toast"));
  });
}

function refreshI18nUi() {
  if (window.ModelGenomeI18n) window.ModelGenomeI18n.applyI18n();
  syncGenreChips();
  renderNav();
  updateCrumb();
  renderAxes(lastReport?.axes);
  renderOverview();
  renderArchitecture();
  renderDna();
  renderSecurity();
  renderExperts();
  renderLayers();
  renderPatches();
  renderDrawer();
  renderSecurityMini(lastReport?.security_inspection);
  renderMeta();
  renderAnalysisStage(lastReport);
  if (lastCompareResult) renderCompare(lastCompareResult);
  if (thetaSettingsCache) renderThetaSettings();
  loadHistoryList();
}

window.__mgRefreshI18n = refreshI18nUi;

function mountPageHelp() {
  document.querySelectorAll("[data-page-help]").forEach((host) => {
    if (host.querySelector(".page-help")) return;
    const id = host.getAttribute("data-page-help");
    const wrap = document.createElement("div");
    wrap.className = "page-help";
    wrap.innerHTML = `<button type="button" class="page-help-btn" aria-describedby="help-${id}"><span aria-hidden="true">📖?</span><span class="sr-only" data-i18n="help.open">この画面のヘルプ</span></button><div class="page-help-panel" id="help-${id}" role="tooltip"><p class="page-help-k" data-i18n="help.k.analyze">何を分析しているか</p><p data-i18n="help.${id}.analyze"></p><p class="page-help-k" data-i18n="help.k.learn">何が分かるか</p><p data-i18n="help.${id}.learn"></p><p class="page-help-k" data-i18n="help.k.decide">何を判断するか</p><p data-i18n="help.${id}.decide"></p></div>`;
    const header = host.querySelector(".center-header") || host.querySelector(".dna-card-hd") || host;
    const lead = header.querySelector(":scope > p");
    if (lead) header.insertBefore(wrap, lead);
    else header.appendChild(wrap);
  });
}

function boot() {
  mountPageHelp();
  if (window.ModelGenomeI18n) window.ModelGenomeI18n.applyI18n();
  syncGenreChips();
  renderNav();
  applyViewVisibility();
  updateCrumb();
  renderAxes(null);
  renderSecurity();
  renderArchitecture();
  renderDna();
  renderExperts();
  renderLayers();
  renderPatches();
  renderOverview();
  renderDrawer();
  renderAnalysisStage(null);
  setDrawerTab("detail");
  initChrome();
  loadVersion();
  loadDiagnose();
  resumeActiveJob();
}

boot();
