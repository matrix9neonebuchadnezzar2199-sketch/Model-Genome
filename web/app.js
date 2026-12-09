const VIEWS = [
  "概要",
  "アーキテクチャ",
  "DNA 鑑定（系統・近縁）",
  "🛡 セキュリティ検査",
  "エキスパート配置",
  "レイヤー差分・比較",
  "無検閲・言語パッチ",
];

let settingsOpen = false;
let thetaSettingsCache = null;
let thetaDownloadJobId = null;
let thetaDownloadPoll = null;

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
  ["coverage", "検査範囲"],
  ["security_assessment", "安全性評価"],
  ["lineage_identification", "系統同定"],
  ["patch_findings", "パッチ所見"],
  ["capability", "能力ティア"],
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

const PILL_CLASS = ["detected", "warning", "clean", "not_applicable", "modified", "matched", "unverified"];

const SEC_MINI = [
  ["無検閲", "uncensored_status"],
  ["追加された層", "added_layers_status"],
  ["追加されたパッチ", "added_patches_status"],
  ["出力改変層", "output_altering_status"],
];

const SEC_CATS = [
  { category: "uncensored", title: "無検閲", statusKey: "uncensored_status", fallbackBlock: "blocks" },
  { category: "added_layer", title: "追加された層", statusKey: "added_layers_status", fallbackBlock: "ple" },
  { category: "added_patch", title: "追加されたパッチ", statusKey: "added_patches_status", fallbackBlock: "head" },
  { category: "output_altering", title: "出力改変層", statusKey: "output_altering_status", fallbackBlock: "blocks" },
  { category: "file_guard", title: "非実行ガード", statusKey: "file_guard_status", fallbackBlock: "embed" },
];

let lastReport = null;
let activeJobId = null;
let jobPollTimer = null;
let lastCompareResult = null;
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
  $("view-overview").hidden = activeView !== 0;
  $("view-architecture").hidden = activeView !== 1;
  $("view-dna").hidden = activeView !== 2;
  $("view-security").hidden = activeView !== 3;
  $("view-experts").hidden = activeView !== 4;
  $("view-layers").hidden = activeView !== 5;
  $("view-patches").hidden = activeView !== 6;
  $("view-settings").hidden = !settingsOpen;
}

function updateCrumb() {
  const name = lastLabel || "（未選択）";
  $("breadcrumb").textContent = settingsOpen
    ? "LLM-DNA > 設定（分析用モデル）"
    : `Model > ${name} > ${VIEWS[activeView]}`;
}

function setView(index) {
  settingsOpen = false;
  activeView = index;
  renderNav();
  applyViewVisibility();
  updateCrumb();
}

function openSettings() {
  settingsOpen = true;
  renderNav();
  applyViewVisibility();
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
  if (hint) hint.textContent = "一覧を読み込み中…";
  try {
    const res = await fetch("/api/settings/theta");
    if (!res.ok) throw new Error("settings failed");
    thetaSettingsCache = await readBody(res);
    renderThetaSettings();
    await loadDiagnose();
  } catch {
    if (hint) hint.textContent = "設定の取得に失敗しました。バックエンドを確認してください。";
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
    hint.textContent = active
      ? `使用中: ${active}（サイドバーの Theta バッジに反映）`
      : "未選択 — 配置済みモデルを「使用する」で有効化してください。";
  }
  host.innerHTML = (thetaSettingsCache.models || [])
    .map((m) => {
      const deployed = m.installed || m.state === "deployed";
      const partial = m.state === "partial";
      const badge = deployed
        ? '<span class="badge ok">配置済み</span>'
        : partial
          ? '<span class="badge warn">未完了</span>'
          : '<span class="badge muted">未配置</span>';
      const rec = m.recommended ? '<span class="badge rec">推奨</span>' : "";
      const activeMark = m.active ? '<span class="badge active">使用中</span>' : "";
      const disk = m.bytes_on_disk ? `ディスク: ${formatBytes(m.bytes_on_disk)}` : "";
      const dlBtn = deployed
        ? ""
        : `<button type="button" class="btn-primary small theta-dl-btn" data-variant="${escHtml(m.variant_id)}">ダウンロード</button>`;
      const useBtn =
        deployed && !m.active
          ? `<button type="button" class="btn-ghost small theta-use-btn" data-variant="${escHtml(m.variant_id)}">使用する</button>`
          : "";
      const delBtn = deployed || partial
        ? `<button type="button" class="btn-danger small theta-del-btn" data-variant="${escHtml(m.variant_id)}">削除</button>`
        : "";
      return `<article class="card theta-settings-card" data-variant="${escHtml(m.variant_id)}">
        <div class="card-row">
          <h2>${escHtml(m.title)} ${rec} ${badge} ${activeMark}</h2>
          <span class="muted small">約 ${escHtml(String(m.size_gb))} GB</span>
        </div>
        <p class="muted">${escHtml(m.effect)}</p>
        <p class="muted small">${escHtml(m.hf_model_repo)} ＋ population（${escHtml(m.population_dataset)}）</p>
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
  if (!thetaDownloadJobId) return;
  try {
    const res = await fetch(`/api/settings/theta/download/${encodeURIComponent(thetaDownloadJobId)}`);
    if (!res.ok) return;
    const job = await readBody(res);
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
      if (job.status === "completed") toast("Theta モデルの配置が完了しました");
      else if (job.status === "failed") toast(job.error || "ダウンロードに失敗しました");
    }
  } catch {
    /* ignore transient */
  }
}

async function startThetaDownload(variantId) {
  if (thetaDownloadJobId) {
    toast("別のダウンロードが進行中です");
    return;
  }
  const res = await fetch("/api/settings/theta/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ variant_id: variantId }),
  });
  if (!res.ok) {
    const err = await readBody(res).catch(() => ({}));
    toast(err.detail || "ダウンロードを開始できませんでした");
    return;
  }
  const body = await readBody(res);
  thetaDownloadJobId = body.job_id;
  stopThetaDownloadPoll();
  thetaDownloadPoll = setInterval(pollThetaDownload, 800);
  pollThetaDownload();
  toast(`${variantId} のダウンロードを開始しました`);
}

function renderNav() {
  const nav = $("nav-views");
  nav.innerHTML = "";
  VIEWS.forEach((label, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${index}: ${label}`;
    if (index === activeView) button.classList.add("active");
    button.addEventListener("click", () => setView(index));
    nav.appendChild(button);
  });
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
      label: node.label || def.label,
      category: node.category || def.category,
      layer_range: node.layer_range || "",
      tensor_count: node.tensor_count || 0,
      quant_summary: node.quant_summary || "",
      status: node.status || "clean",
      badges: node.badges || [],
      sparkline: node.sparkline || [],
      tensors_preview: node.tensors_preview || [],
      summary: node.summary || "",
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
    if (Number.isFinite(count) && count > 0) item.appendChild(document.createTextNode(` (${count}本)`));
    legend.appendChild(item);
  });
}

function primaryText(lineage) {
  if (!lineage) return "未解析";
  const hasBody = lineage.top_candidates?.length || lineage.composition?.length || lineage.primary_match;
  if (!hasBody) return "基準一致なし";
  if (lineage.primary_match) return `最有力: ${lineage.primary_match} (${ntext(lineage.primary_pct, 1)}%)`;
  return "候補抽出済み";
}

function candidateRows(candidates, analyzed) {
  if (!analyzed) {
    return `<tr><td colspan="5" class="muted">モデルを解析すると、基準指紋・構造幾何・Theta 近傍による一致率が表示されます。</td></tr>`;
  }
  if (!candidates?.length) {
    return `<tr><td colspan="5" class="muted">基準指紋 DB に一致する候補が見つかりませんでした。</td></tr>`;
  }
  return candidates.slice(0, 5).map((candidate, index) => {
    const pct = clampPct(candidate.similarity_pct);
    const method = METHOD_LABELS[candidate.method] || candidate.method || "—";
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
}

function guardHtml(fileGuard, sec) {
  if (!fileGuard || !Object.keys(fileGuard).length) {
    return `<p class="muted">解析後に前後 SHA-256 を表示します。</p>`;
  }
  const status = sec?.file_guard_status || (fileGuard.unchanged ? "clean" : "detected");
  let verdict = "—";
  if (fileGuard.unchanged === true) verdict = "不変";
  if (fileGuard.unchanged === false) verdict = "変化あり";
  return `<div class="kv"><span>状態</span><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></div>
    <div class="kv"><span>判定</span><span>${escHtml(verdict)}</span></div>
    <div class="kv"><span>before</span><span class="mono">${escHtml(fileGuard.before_sha256 || "—")}</span></div>
    <div class="kv"><span>after</span><span class="mono">${escHtml(fileGuard.after_sha256 || "—")}</span></div>
    <div class="kv"><span>size</span><span class="mono">${escHtml(fileGuard.size ?? "—")}</span></div>`;
}

// 5 軸は独立した判定のまま出す。一致率や検出件数と足し合わせない。
function renderAxes(axes) {
  const html = AXIS_ORDER.map(([key, label]) => {
    const raw = axes ? axes[key] : "";
    const value = raw == null || raw === "" ? "—" : String(raw);
    return `<dt>${escHtml(label)}</dt><dd>${escHtml(value)}</dd>`;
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
  SEC_MINI.forEach(([label, key]) => {
    const status = sec?.[key] || "";
    const row = document.createElement("button");
    row.type = "button";
    row.className = "sec-mini-row";
    row.innerHTML = `<span>${escHtml(label)}</span><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span>`;
    row.addEventListener("click", () => setView(3));
    host.appendChild(row);
  });
}

function securityCard(cat, sec) {
  const finding = findingByCategory(sec, cat.category) || {};
  const status = finding.status || sec?.[cat.statusKey] || "";
  const jump = BLOCK_IDS.includes(finding.target_block_id) ? finding.target_block_id : cat.fallbackBlock;
  const layers = (finding.affected_layers || []).map((layer) => escHtml(layer)).join(", ") || "—";
  const tensors = (finding.affected_tensors || []).map((name) => escHtml(name)).join(", ") || "—";
  return `<article class="sec-finding ${sevClass(finding.severity)}">
      <div class="card-row">
        <strong>${escHtml(finding.title || cat.title)}</strong>
        <span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span>
      </div>
      <div class="spec-grid">
        <div class="spec-item"><span class="k">影響範囲</span><span class="v">${escHtml(finding.impact_scope || "—")}</span></div>
        <div class="spec-item"><span class="k">影響層</span><span class="v">${layers}</span></div>
      </div>
      <div class="mono">${tensors}</div>
      <p>${escMultiline(finding.evidence || "—")}</p>
      <button type="button" class="btn-ghost small" data-jump-block="${jump}">ブロック詳細を見る →</button>
    </article>`;
}

function renderSecurityCards(sec) {
  $("security-findings-host").innerHTML = SEC_CATS.map((cat) => securityCard(cat, sec)).join("");
  if (!lastReport) {
    $("security-headline").textContent = "未解析";
    return;
  }
  const alerts = alertCount(sec);
  $("security-headline").textContent = alerts ? `要確認 ${alerts} 件` : "異常なし";
}

function renderSecurity() {
  const sec = lastReport?.security_inspection;
  renderSecurityMini(sec);
  renderSecurityCards(sec);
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
  const title = escHtml(`${layerLabel(cell.layer)} #${itext(cell.expert_index)} ${cell.genre || ""} ${cell.output_impact || ""}`);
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
  $("expert-summary-meta").textContent = `表示 ${shown} / 標本 ${experts.length} / 総数 ${summary.total_experts ?? experts.length}`;
}

function renderExpertGrid(list, selectedKey) {
  const host = $("expert-full-grid");
  if (!list.length) {
    host.innerHTML = `<p class="muted empty-note">この条件のエキスパートはありません。</p>`;
    return;
  }
  let lastGenre = null;
  const html = list.map((cell) => {
    let header = "";
    if (expertMode === "genre" && expertGenre === "all" && cell.genre !== lastGenre) {
      lastGenre = cell.genre;
      const color = GENRE_COLORS[cell.genre] || "#64748b";
      header = `<div class="genre-label"><i class="dna-swatch" style="background:${color}"></i>${escHtml(cell.genre || "未分類")}</div>`;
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
    host.innerHTML = `<p class="muted empty-note">解析後に配置を表示します。</p>`;
    return;
  }
  host.innerHTML = list.map((cell) => expertButton(cell, selectedKey, true)).join("");
}

function affinityBars(scores) {
  return GENRES.map((genre) => {
    const value = clamp01(scores?.[genre]);
    const width = (value * 100).toFixed(1);
    return `<div class="score-row">
        <div><span>${escHtml(genre)}</span><span>${width}%</span></div>
        <div class="bar-track"><span class="bar-fill" style="width:${width}%;background:${GENRE_COLORS[genre]}"></span></div>
      </div>`;
  }).join("");
}

function renderExpertDetail(cell) {
  const body = $("expert-detail-body");
  const jump = $("btn-exp-block");
  const copy = $("btn-exp-copy");
  if (!cell) {
    body.innerHTML = `<p class="muted">セルをクリックすると各エキスパートの詳細が表示されます。</p>`;
    jump.disabled = true;
    copy.disabled = true;
    return;
  }
  jump.disabled = false;
  copy.disabled = false;
  const impact = ["high", "medium", "low"].includes(cell.output_impact) ? cell.output_impact : "low";
  const impactTone = impact === "high" ? "danger-text" : impact === "medium" ? "warn-text" : "ok-text";
  const tokens = (cell.anchor_tokens || []).map((token) => `<span class="token-chip">${escHtml(token)}</span>`).join("");
  body.innerHTML = `<div class="card-row">
      <strong>${escHtml(layerLabel(cell.layer))} · Expert #${escHtml(itext(cell.expert_index))}</strong>
      <span class="sec-pill ${pillClass(cell.modified ? "modified" : cell.blake2b_status)}">${escHtml(cell.modified ? "改変" : statusLabel(cell.blake2b_status))}</span>
    </div>
    <div class="spec-grid">
      <div class="spec-item"><span class="k">主ジャンル</span><span class="v">${escHtml(cell.genre || "—")}</span></div>
      <div class="spec-item"><span class="k">量子化</span><span class="v">${escHtml(cell.quant_type || "—")}</span></div>
      <div class="spec-item"><span class="k">ルータ ||w||₂</span><span class="v">${escHtml(ntext(cell.router_norm, 3))}</span></div>
      <div class="spec-item"><span class="k">共有相関</span><span class="v">${escHtml(ntext(cell.shared_overlap, 3))}</span></div>
      <div class="spec-item"><span class="k">出力影響度</span><span class="v ${impactTone}">${escHtml(impact.toUpperCase())}</span></div>
      <div class="spec-item"><span class="k">blake2b 状態</span><span class="v">${escHtml(statusLabel(cell.blake2b_status))}</span></div>
    </div>
    <div class="muted">6 ジャンル親和</div>
    ${affinityBars(cell.genre_scores)}
    <div class="muted">代表アンカー語彙</div>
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
  if (!analyzed) return `<tr><td colspan="9" class="muted">解析後に層差分を表示します。</td></tr>`;
  if (!rows?.length) return `<tr><td colspan="9" class="muted">層差分はありません。</td></tr>`;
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

function renderCompare(result) {
  const sample = (result.modified_sample || []).slice(0, 20).map((row) => `<tr>
      <td class="mono">${escHtml(row.name)}</td>
      <td class="mono">${escHtml(row.hash_a)}</td>
      <td class="mono">${escHtml(row.hash_b)}</td>
      <td>${escHtml(row.type_a)}</td>
      <td>${escHtml(row.type_b)}</td>
      <td>${escHtml(row.role)}</td>
    </tr>`).join("");
  const notes = (result.notes || []).map((note) => `<li>${escHtml(note)}</li>`).join("");
  $("compare-result").innerHTML = `<p><strong>一致率 ${escHtml(ntext(result.similarity_pct, 1))}%</strong>
      · 共通 ${escHtml(ntext(result.common_tensors))}
      · 同一 ${escHtml(ntext(result.identical_tensors))}
      · 改変 ${escHtml(ntext(result.modified_tensors))}</p>
    <p class="muted">${escHtml(result.format_a)} / ${escHtml(result.format_b)} · A ${escHtml(result.path_a)} · B ${escHtml(result.path_b)}</p>
    <h3>追加テンソル</h3>${monoList(result.added_in_b, "なし")}
    <h3>削除テンソル</h3>${monoList(result.removed_in_b, "なし")}
    <h3>出力改変</h3>${monoList(result.output_altering_changes, "なし")}
    <h3>層別差分</h3>
    <div class="table-wrap"><table class="dna-table">
      <thead><tr><th>層</th><th>ブロック</th><th>テンソル</th><th>改変</th><th>差分</th><th>拒否射影</th><th>タグ</th><th>サンプル</th><th>状態</th></tr></thead>
      <tbody>${deltaRows(result.layer_diffs, true)}</tbody>
    </table></div>
    ${sample ? `<h3>改変サンプル</h3><div class="table-wrap"><table class="dna-table"><thead><tr><th>name</th><th>hash_a</th><th>hash_b</th><th>type_a</th><th>type_b</th><th>role</th></tr></thead><tbody>${sample}</tbody></table></div>` : ""}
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
      ${monoList(tensors, "該当テンソルなし")}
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
    : "拒否方向の射影と、無検閲・語彙・LoRA・テンプレートの根拠です。";
  const series = refusalSeries(lastReport);
  $("refusal-chart").innerHTML = series.points.length
    ? `<p class="muted">ソース: ${escHtml(series.source)}</p>${refusalSvg(series.points)}`
    : `<p class="muted">射影系列はまだありません。</p>`;
  const absent = "この所見は検出されていません。";
  const templateNotes = (lastReport?.notes || []).filter((note) => /template|jinja|chat_template/i.test(String(note)));
  const cards = [
    patchCard(
      "無検閲（Abliteration）",
      uncensored?.status || (patch === "abliteration_signature" ? "detected" : lastReport ? "clean" : ""),
      uncensored?.evidence || (patch === "abliteration_signature" ? "拒否方向射影の欠落所見です。" : absent),
      uncensored?.affected_tensors || []
    ),
    patchCard(
      "日本語語彙パッチ",
      patch === "ja_vocab_patch" ? "detected" : lastReport ? "clean" : "",
      patch === "ja_vocab_patch" ? addedPatch?.evidence || "日本語語彙パッチの所見です。" : absent,
      patch === "ja_vocab_patch" ? addedPatch?.affected_tensors || [] : []
    ),
    patchCard(
      "焼き込み LoRA",
      patch === "lora_baked_head" ? "detected" : lastReport ? "clean" : "",
      patch === "lora_baked_head" ? addedPatch?.evidence || "LM ヘッドへの低ランク焼込の所見です。" : absent,
      patch === "lora_baked_head" ? addedPatch?.affected_tensors || [] : []
    ),
    patchCard(
      "テンプレート異常",
      assessment === "template_anomaly" ? "detected" : templateNotes.length ? "warning" : lastReport ? "clean" : "",
      templateNotes.join("\n") || (assessment === "template_anomaly" ? "テンプレート異常の所見です。" : absent),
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
  text.textContent = isFull ? "Stage 2 厳密検証済" : "Stage 1 即時分析";
  if (deepBtn) {
    deepBtn.hidden = isFull || data?.can_deep_verify === false;
  }
}

function hideJobProgress() {
  const box = $("job-progress");
  if (box) box.hidden = true;
  if (jobPollTimer) {
    clearInterval(jobPollTimer);
    jobPollTimer = null;
  }
  activeJobId = null;
}

function showJobProgress(pct, label) {
  const box = $("job-progress");
  const fill = $("job-progress-fill");
  const lbl = $("job-progress-label");
  if (!box || !fill || !lbl) return;
  box.hidden = false;
  fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
  lbl.textContent = label || "実行中…";
}

async function pollJob(jobId, onDone) {
  hideJobProgress();
  activeJobId = jobId;
  const tick = async () => {
    if (activeJobId !== jobId) return;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (activeJobId !== jobId) return;
      const body = await readBody(res);
      if (activeJobId !== jobId) return;
      if (!res.ok) {
        hideJobProgress();
        $("status").textContent = errorDetail(body, "ジョブ取得失敗");
        $("status").classList.add("error");
        return;
      }
      const procBytes = Number(body.bytes_processed) || 0;
      const bytesHint = procBytes > 0 ? ` (${(procBytes / (1024 * 1024)).toFixed(1)} MB)` : "";
      showJobProgress(body.progress_pct || 0, `${body.status}${bytesHint} — ${body.current_label || body.kind || ""}`);
      if (body.status === "completed" && body.result) {
        hideJobProgress();
        onDone(body.result);
        return;
      }
      if (body.status === "failed") {
        hideJobProgress();
        $("status").textContent = body.error || "ジョブ失敗";
        $("status").classList.add("error");
        return;
      }
      if (body.status === "cancelled") {
        hideJobProgress();
        $("status").textContent = "ジョブをキャンセルしました。";
        return;
      }
    } catch (err) {
      hideJobProgress();
      $("status").textContent = "ジョブ状態の取得に失敗しました。";
      $("status").classList.add("error");
    }
  };
  await tick();
  jobPollTimer = setInterval(tick, 800);
}

async function startDeepAnalyze() {
  const path = $("path-input").value.trim();
  if (!path || requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  try {
    const res = await fetch("/api/jobs/deep-analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      // 409 は同時実行ガード。サーバ detail を出し、操作ロックを戻す。
      $("status").textContent = errorDetail(body, res.statusText);
      $("status").classList.add("error");
      setBusy(false);
      return;
    }
    $("status").textContent = "Stage 2 厳密検証を開始しました…";
    setBusy(false);
    await pollJob(body.job_id, (result) => {
      $("status").textContent = "Stage 2 厳密検証が完了しました。";
      renderReport(result);
    });
  } catch (err) {
    $("status").textContent = "Stage 2 の開始に失敗しました。";
    $("status").classList.add("error");
    setBusy(false);
  }
}

async function startDeepCompare() {
  const pathA = $("compare-path-a").value.trim();
  const pathB = $("compare-path-b").value.trim();
  if (!pathA || !pathB || requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  try {
    const res = await fetch("/api/jobs/deep-compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path_a: pathA, path_b: pathB }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      // 409 は同時実行ガード。サーバ detail を出し、操作ロックを戻す。
      $("status").textContent = errorDetail(body, res.statusText);
      $("status").classList.add("error");
      setBusy(false);
      return;
    }
    $("status").textContent = "Stage 2 厳密比較を開始しました…";
    setBusy(false);
    await pollJob(body.job_id, (result) => {
      $("status").textContent = `Stage 2 比較完了: 一致率 ${ntext(result.similarity_pct, 1)}%`;
      renderCompare(result);
    });
  } catch (err) {
    $("status").textContent = "Stage 2 比較の開始に失敗しました。";
    $("status").classList.add("error");
    setBusy(false);
  }
}

function renderMeta() {
  const meta = lastReport?.metadata;
  if (!meta) {
    $("meta-body").textContent = "ファイルを選択して DNA分析 を実行してください。";
    return;
  }
  const lines = [];
  const shard = lastReport?.shard_info;
  if (shard?.split_count > 1) {
    lines.push(`分割シャード: ${shard.split_count} 本`);
    lines.push(`合算サイズ: ${(shard.combined_bytes / (1024 ** 3)).toFixed(2)} GB`);
  }
  [
    ["architecture", "アーキテクチャ"],
    ["tensor_count", "テンソル数"],
    ["size_gb", "サイズ GB"],
    ["shards", "シャード"],
    ["bpw", "BPW"],
  ].forEach(([key, label]) => {
    if (meta[key] != null && meta[key] !== "") lines.push(`${label}: ${meta[key]}`);
  });
  if (meta.quant_hist && typeof meta.quant_hist === "object") {
    const hist = Object.entries(meta.quant_hist)
      .map(([key, value]) => `${key}=${typeof value === "object" ? JSON.stringify(value) : value}`)
      .join(", ");
    if (hist) lines.push(`量子化: ${hist}`);
  }
  const known = new Set(["architecture", "tensor_count", "size_gb", "shards", "bpw", "quant_hist"]);
  Object.entries(meta).forEach(([key, value]) => {
    if (known.has(key) || value == null || typeof value === "object") return;
    lines.push(`${key}: ${value}`);
  });
  const sha = lastReport?.file_guard?.before_sha256;
  if (sha) lines.push(`SHA-256: ${sha}`);
  $("meta-body").textContent = lines.join("\n") || "諸元はありません。";
}

function renderDrawerDetail(block) {
  $("drawer-block-title").textContent = `選択: ${block.label}`;
  const status = ["clean", "modified", "warning"].includes(block.status) ? block.status : "clean";
  const previews = (block.tensors_preview || []).map((name) => `<li class="mono">${escHtml(name)}</li>`).join("") || `<li class="muted">—</li>`;
  $("drawer-block-body").innerHTML = `<div class="spec-grid">
      <div class="spec-item"><span class="k">カテゴリ</span><span class="v">${escHtml(block.category || "—")}</span></div>
      <div class="spec-item"><span class="k">層範囲</span><span class="v">${escHtml(block.layer_range || "—")}</span></div>
      <div class="spec-item"><span class="k">テンソル数</span><span class="v">${escHtml(ntext(block.tensor_count))}</span></div>
      <div class="spec-item"><span class="k">量子化</span><span class="v">${escHtml(block.quant_summary || "—")}</span></div>
      <div class="spec-item"><span class="k">状態</span><span class="v"><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></span></div>
    </div>
    <p>${escMultiline(block.summary || "—")}</p>
    <div class="muted">プレビュー</div>
    <ul>${previews}</ul>`;
}

function renderDrawerEvidence(block) {
  const notes = lastReport?.notes || [];
  const noteHtml = notes.length ? `<ul>${notes.map((note) => `<li>${escHtml(note)}</li>`).join("")}</ul>` : `<p class="muted">ノートはありません。</p>`;
  const samples = lastReport?.tensors_sample || [];
  const rows = samples.length
    ? samples
        .map((row) => `<tr><td class="mono">${escHtml(row.name || "")}</td><td class="mono">${escHtml(row.type || row.dtype || "")}</td><td class="mono">${escHtml(row.blake2b || "—")}</td></tr>`)
        .join("")
    : `<tr><td colspan="3" class="muted">ハッシュ標本はありません。</td></tr>`;
  $("drawer-evidence-body").innerHTML = `<p>${escMultiline(block.evidence || "—")}</p>
    <h3 class="muted">tensors_sample</h3>
    <div class="table-wrap"><table class="dna-table"><thead><tr><th>name</th><th>type</th><th>blake2b</th></tr></thead><tbody>${rows}</tbody></table></div>
    <h3 class="muted">解析ノート</h3>${noteHtml}`;
}

function lineageSummaryHtml(lineage) {
  if (!lineage) return `<p class="muted">未解析</p>`;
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
    return `<div class="kv"><span>${escHtml(cat.title)}</span><span class="sec-pill ${pillClass(status)}">${escHtml(statusLabel(status))}</span></div>`;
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

function renderThetaStatusBadge() {
  const c2 = diagnoseReport?.gates?.C2 || {};
  const state = diagnoseState === "error"
    ? "missing"
    : ["running", "staged_no_runtime", "incomplete", "missing"].includes(c2.runtime_state)
      ? c2.runtime_state
      : c2.available
        ? "running"
        : "missing";
  const label = diagnoseState === "loading"
    ? "Theta 診断中…"
    : diagnoseState === "error"
      ? "Theta 診断不可"
      : c2.display_label || (c2.available ? `Theta (${c2.model_version || "1B"}) 起動中` : "Theta 未配置 (Tier 1 静的のみ)");
  const tip = c2.reason || (c2.models_dir ? `配置先: ${c2.models_dir}` : "Theta エンジン状態");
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
  const modelVer = c2.model_version || "未配置";
  const neighbors = Array.isArray(theta?.neighbors) ? theta.neighbors.slice(0, 8) : [];
  const neighborHtml = neighbors.length ? neighbors.map((item) => `<div class="spec-item">${formatNeighbor(item)}</div>`).join("") : `<p class="muted">近傍なし</p>`;
  const statusDetail = theta?.status ? `${c2.display_label || "—"} / 解析: ${theta.status}` : (c2.display_label || "—");
  const canRunStage2 = theta?.status === "ready" && lastReport && $("path-input")?.value?.trim();
  const stage2Action = canRunStage2
    ? `<div class="theta-stage2-action"><button type="button" class="btn-primary small" id="theta-run-stage2-btn">▶ Stage 2 で Theta 128D 照合を実行</button></div>`
    : "";
  $("theta-body").innerHTML = `<div class="kv"><span>モデル</span><span>${escHtml(modelVer)}</span></div>
    <div class="kv"><span>状態</span><span>${escHtml(statusDetail)}</span></div>
    <div class="kv"><span>理由</span><span>${escHtml(reason || "—")}</span></div>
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
  return `<div class="gate-row"><strong>${escHtml(id)}</strong><span class="sec-pill ${ok ? "clean" : "warning"}">${ok ? "OK" : "停止"}</span><span class="muted">${reason}</span>${checks}</div>`;
}

function fillGates(host) {
  if (diagnoseState === "error") {
    host.innerHTML = `<p class="muted">診断を取得できませんでした。</p>`;
    return;
  }
  if (diagnoseState !== "ready" || !diagnoseReport?.gates) {
    host.innerHTML = `<p class="muted">診断を取得しています。</p>`;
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

function renderReport(data, labelOverride) {
  lastReport = data;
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
  return fallback || "リクエストに失敗しました";
}

async function analyze() {
  const path = $("path-input").value.trim();
  if (!path) {
    $("status").textContent = "パスを入力するか「📂 ファイル選択」から分析対象モデルを選択してください。";
    $("status").classList.add("error");
    return;
  }
  if (requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  $("status").textContent = "解析中…";
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      $("status").textContent = errorDetail(body, res.statusText);
      $("status").classList.add("error");
      return;
    }
    $("status").textContent = `job: ${body.job?.status || "?"}`;
    renderReport(body);
  } catch (err) {
    $("status").textContent = "解析リクエストに失敗しました。";
    $("status").classList.add("error");
  } finally {
    setBusy(false);
  }
}

async function runCompare() {
  const pathA = $("compare-path-a").value.trim();
  const pathB = $("compare-path-b").value.trim();
  if (!pathA || !pathB) {
    $("status").textContent = "比較にはモデル A と B のパスが必要です。";
    $("status").classList.add("error");
    return;
  }
  if (requestBusy) return;
  setBusy(true);
  $("status").classList.remove("error");
  $("status").textContent = "比較中…";
  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path_a: pathA, path_b: pathB }),
    });
    const body = await readBody(res);
    if (!res.ok) {
      const message = errorDetail(body, res.statusText);
      $("status").textContent = message;
      $("status").classList.add("error");
      $("compare-result").innerHTML = `<p class="status error">${escHtml(message)}</p>`;
      return;
    }
    $("status").textContent = `比較完了: 一致率 ${ntext(body.similarity_pct, 1)}%`;
    renderCompare(body);
    toast("比較が完了しました");
  } catch (err) {
    $("status").textContent = "比較リクエストに失敗しました。";
    $("status").classList.add("error");
  } finally {
    setBusy(false);
  }
}

async function copyText(text, okMessage) {
  try {
    if (!navigator.clipboard) throw new Error("clipboard unavailable");
    await navigator.clipboard.writeText(text);
    toast(okMessage);
  } catch (err) {
    toast("コピーに失敗しました");
  }
}

async function loadVersion() {
  try {
    const res = await fetch("/api/version");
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
  const res = await fetch("/api/pick-file", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      initial_dir: initialDir || null,
      title,
    }),
  });
  const body = await readBody(res);
  if (!res.ok) {
    throw new Error(errorDetail(body, "ファイル選択に失敗しました"));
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
  status.textContent = "ファイル選択ダイアログを開いています…";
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
    const message = err instanceof Error && err.message ? err.message : "ファイル選択に失敗しました。";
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
  $("status").textContent = `選択済み: ${fileNameFromPath(path)} — 「DNA分析」を押して解析を開始できます`;
}

async function pickAnalyzeTarget() {
  const path = await openModelFileDialog($("path-input"), "分析対象モデルを選択");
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
  const path = await openModelFileDialog($("path-input"), "分析対象モデルを選択");
  if (!path) return;
  await analyze();
}

async function pickComparePath(inputId, title) {
  const path = await openModelFileDialog($(inputId), title);
  if (!path) return;
  $("status").classList.remove("error");
  $("status").textContent = `選択済み: ${fileNameFromPath(path)}`;
}

async function loadDiagnose() {
  try {
    const res = await fetch("/api/diagnose");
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
  const deepVerifyBtn = $("deep-verify-btn");
  if (deepVerifyBtn) deepVerifyBtn.addEventListener("click", () => startDeepAnalyze());
  const jobCancelBtn = $("job-cancel-btn");
  if (jobCancelBtn) {
    jobCancelBtn.addEventListener("click", async () => {
      if (!activeJobId) return;
      await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST" });
      hideJobProgress();
      $("status").textContent = "キャンセル要求を送信しました。";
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
      toast(c2?.display_label || "Theta 状態を表示しました");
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
        await fetch("/api/settings/theta/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ variant_id: use.dataset.variant }),
        });
        await loadThetaSettings();
        toast(`${use.dataset.variant} を使用中に設定しました`);
      }
      if (del) {
        if (!window.confirm(`${del.dataset.variant} を削除しますか？`)) return;
        await fetch(`/api/settings/theta/${encodeURIComponent(del.dataset.variant)}`, { method: "DELETE" });
        await loadThetaSettings();
        toast("削除しました");
      }
    });
  }
  const thetaDlCancel = $("theta-dl-cancel-btn");
  if (thetaDlCancel) {
    thetaDlCancel.addEventListener("click", async () => {
      if (!thetaDownloadJobId) return;
      await fetch(`/api/settings/theta/download/${encodeURIComponent(thetaDownloadJobId)}/cancel`, {
        method: "POST",
      });
      toast("キャンセル要求を送信しました");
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
    copyText(sha, "SHA-256 をコピーしました");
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
    copyText(JSON.stringify(cell, null, 2), "エキスパート JSON をコピーしました");
  });
  $("compare-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    runCompare();
  });
  $("compare-pick-a").addEventListener("click", () => {
    pickComparePath("compare-path-a", "モデル A を選択");
  });
  $("compare-pick-b").addEventListener("click", () => {
    pickComparePath("compare-path-b", "モデル B を選択");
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
    setStatus("LLM-DNA バックエンドを終了しています…", false);
    try {
      await fetch("/api/shutdown", { method: "POST" });
    } catch {
      // 応答直前に終了した場合も正常扱いとする。
    }
    $("shutdown-confirm").hidden = true;
    setStatus("LLM-DNA を終了しました。このブラウザタブを閉じてください。", false);
    toast("LLM-DNA を終了しました");
  });
}

function boot() {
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
  setDrawerTab("detail");
  initChrome();
  loadVersion();
  loadDiagnose();
}

boot();
