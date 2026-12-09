(function () {
  const GENRE_ORDER = [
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
    "汎用・構造": "#94a3b8",
  };

  function t(key, vars) {
    return window.ModelGenomeI18n ? window.ModelGenomeI18n.t(key, vars) : key;
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function flowById(report) {
    const map = {};
    (report?.flow || []).forEach((node) => {
      if (node && node.id) map[node.id] = node;
    });
    return map;
  }

  function avgRefusal(report) {
    const items = report?.layer_deltas || [];
    const vals = items.map((x) => x.refusal_projection).filter((v) => typeof v === "number" && Number.isFinite(v));
    if (!vals.length) return null;
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  }

  function alertCount(report) {
    const sec = report?.security_inspection;
    return (sec?.findings || []).filter((f) => f.status === "detected" || f.status === "warning").length;
  }

  function statusStroke(status, selected) {
    if (selected) return "#a78bfa";
    if (status === "modified") return "#fb7185";
    if (status === "warning") return "#fbbf24";
    return "#34d399";
  }

  function genreCounts(report) {
    const dist = report?.expert_summary?.genre_distribution || {};
    const out = {};
    GENRE_ORDER.forEach((g) => {
      out[g] = Number(dist[g]) || 0;
    });
    return out;
  }

  function isMoe(report) {
    if (!report) return false;
    return Number(report.expert_summary?.total_experts ?? 0) > 0;
  }

  function shortQuant(text) {
    const raw = String(text || "").trim();
    if (!raw) return "—";
    const first = raw.split(/[,/]/)[0].trim();
    return first.length > 14 ? `${first.slice(0, 13)}…` : first;
  }

  function buildDonut(counts, total, cx, cy, r, ri) {
    if (total <= 0) {
      return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--border)" stroke-width="${r - ri}" opacity="0.45"/>`;
    }
    let angle = -Math.PI / 2;
    const segs = [];
    GENRE_ORDER.forEach((genre) => {
      const n = counts[genre] || 0;
      if (n <= 0) return;
      const slice = (n / total) * Math.PI * 2;
      if (slice >= Math.PI * 1.999) {
        const col = GENRE_COLORS[genre] || "#64748b";
        segs.push(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${col}" stroke-width="${r - ri}"/>`);
        return;
      }
      const x1 = cx + r * Math.cos(angle);
      const y1 = cy + r * Math.sin(angle);
      angle += slice;
      const x2 = cx + r * Math.cos(angle);
      const y2 = cy + r * Math.sin(angle);
      const large = slice > Math.PI ? 1 : 0;
      const col = GENRE_COLORS[genre] || "#64748b";
      segs.push(
        `<path d="M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}" fill="none" stroke="${col}" stroke-width="${r - ri}" stroke-linecap="butt"/>`,
      );
    });
    return segs.join("");
  }

  function hexPoints(cx, cy, r) {
    const pts = [];
    for (let i = 0; i < 6; i += 1) {
      const a = (Math.PI / 180) * (60 * i - 30);
      pts.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`);
    }
    return pts.join(" ");
  }

  function sparklinePath(values, x, y, w, h) {
    const vals = (values || []).filter((v) => Number.isFinite(Number(v)));
    if (vals.length < 2) return "";
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const span = max - min || 1;
    const step = w / (vals.length - 1);
    let d = "";
    vals.forEach((v, i) => {
      const px = x + i * step;
      const py = y + h - ((Number(v) - min) / span) * h;
      d += i === 0 ? `M ${px.toFixed(1)} ${py.toFixed(1)}` : ` L ${px.toFixed(1)} ${py.toFixed(1)}`;
    });
    return `<path d="${d}" fill="none" stroke="var(--neon)" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>`;
  }

  function cornerBrackets(x, y, w, h, len, color) {
    const l = len || 14;
    const c = color || "var(--neon)";
    return `<g stroke="${c}" stroke-width="1.8" fill="none" opacity="0.75">
      <path d="M ${x} ${y + l} L ${x} ${y} L ${x + l} ${y}"/>
      <path d="M ${x + w - l} ${y} L ${x + w} ${y} L ${x + w} ${y + l}"/>
      <path d="M ${x} ${y + h - l} L ${x} ${y + h} L ${x + l} ${y + h}"/>
      <path d="M ${x + w - l} ${y + h} L ${x + w} ${y + h} L ${x + w} ${y + h - l}"/>
    </g>`;
  }

  let selectedNode = "";
  let loading = false;

  function setLoading(on) {
    loading = !!on;
    const card = document.getElementById("overview-schematic-card");
    if (card) card.classList.toggle("schematic-loading", loading);
  }

  function renderSvg(report) {
    const flow = flowById(report);
    const analyzed = !!report;
    const moe = isMoe(report);
    const showHexBand = !analyzed || moe;
    const residualWarn =
      report &&
      (report.security_inspection?.uncensored_status === "detected" ||
        report.security_inspection?.uncensored_status === "warning");

    const w = 1120;
    const h = 486;

    function flowNode(id, x, y, bw, bh, titleKey, subKey, blockId) {
      const node = flow[blockId];
      const status = analyzed ? node?.status || "clean" : "clean";
      const selected = selectedNode === id;
      const stroke = statusStroke(status, selected);
      const tc = analyzed ? node?.tensor_count ?? 0 : "—";
      const q = analyzed ? shortQuant(node?.quant_summary) : "—";
      const title = t(titleKey);
      const sub = t(subKey);
      const cx = x + bw / 2;
      const hasSpark = blockId === "blocks" && analyzed && node?.sparkline?.length >= 2;
      const spark = hasSpark ? sparklinePath(node.sparkline, x + 16, y + bh - 20, bw - 32, 12) : "";
      const metricY = hasSpark ? y + 77 : y + 85;
      const glow = selected ? 'filter="url(#mgGlowStrong)"' : 'filter="url(#mgGlowSoft)"';

      return `<g class="schematic-node${selected ? " selected" : ""}" tabindex="0" role="button"
        data-node-id="${esc(id)}" data-block="${esc(blockId)}" aria-label="${esc(title)} ${esc(sub)}">
        <rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="12" fill="url(#mgNodeFill)" stroke="${stroke}" stroke-width="${selected ? 2.4 : 1.7}" ${glow}/>
        <line x1="${x + 12}" y1="${y + 1.5}" x2="${x + bw - 12}" y2="${y + 1.5}" stroke="${stroke}" stroke-width="1.5" opacity="0.65"/>
        <circle cx="${x + 14}" cy="${y + 18}" r="4" fill="${stroke}"/>
        <text x="${cx + 5}" y="${y + 22}" text-anchor="middle" fill="var(--neon)" font-size="11.5" font-weight="800" letter-spacing="0.04em">${esc(title)}</text>
        <line x1="${x + 14}" y1="${y + 33}" x2="${x + bw - 14}" y2="${y + 33}" stroke="var(--border)" stroke-width="0.9"/>
        <text x="${cx}" y="${y + 56}" text-anchor="middle" fill="var(--text)" font-size="13.5" font-weight="700">${esc(sub)}</text>
        <text x="${cx}" y="${metricY}" text-anchor="middle" fill="var(--muted)" font-size="11.5" font-family="ui-monospace, Consolas, monospace">${esc(t("schematic.tensors"))}: ${esc(tc)} · ${esc(q)}</text>
        ${spark}
      </g>`;
    }

    const modeBadge = loading
      ? t("schematic.mode.loading")
      : !analyzed
        ? t("schematic.mode.empty")
        : moe
          ? t("schematic.mode.moe")
          : t("schematic.mode.dense");

    let body = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet" aria-labelledby="schematic-svg-title">
      <title id="schematic-svg-title">${esc(t("schematic.title"))}</title>
      <defs>
        <pattern id="mgGrid" width="40" height="40" patternUnits="userSpaceOnUse">
          <path d="M 40 0 L 0 0 0 40" fill="none" stroke="var(--schem-grid)" stroke-width="0.8"/>
          <circle cx="0" cy="0" r="1.1" fill="var(--schem-dot)"/>
        </pattern>
        <radialGradient id="mgBgAura" cx="50%" cy="22%" r="65%">
          <stop offset="0%" stop-color="var(--schem-aura-1)"/>
          <stop offset="55%" stop-color="var(--schem-aura-2)"/>
          <stop offset="100%" stop-color="transparent"/>
        </radialGradient>
        <linearGradient id="mgNodeFill" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="var(--schem-card-top)"/>
          <stop offset="100%" stop-color="var(--schem-card-bot)"/>
        </linearGradient>
        <linearGradient id="mgBandFill" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="var(--schem-band-top)"/>
          <stop offset="100%" stop-color="var(--schem-band-bot)"/>
        </linearGradient>
        <linearGradient id="mgPipeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#00d4ff"/>
          <stop offset="50%" stop-color="#8b5cf6"/>
          <stop offset="100%" stop-color="#34d399"/>
        </linearGradient>
        <filter id="mgGlowSoft" x="-15%" y="-15%" width="130%" height="130%">
          <feDropShadow dx="0" dy="4" stdDeviation="4" flood-color="#000000" flood-opacity="0.28"/>
        </filter>
        <filter id="mgGlowStrong" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="0" stdDeviation="6" flood-color="#8b5cf6" flood-opacity="0.7"/>
        </filter>
        <marker id="mgArrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
          <path d="M0,0.8 L7,4 L0,7.2 Z" fill="var(--neon)"/>
        </marker>
        <marker id="mgArrowWarn" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
          <path d="M0,0.8 L7,4 L0,7.2 Z" fill="#fbbf24"/>
        </marker>
      </defs>

      <rect x="0" y="0" width="${w}" height="${h}" rx="12" fill="var(--schem-bg)"/>
      <rect x="0" y="0" width="${w}" height="${h}" rx="12" fill="url(#mgBgAura)"/>
      <rect x="0" y="0" width="${w}" height="${h}" rx="12" fill="url(#mgGrid)"/>
      <rect x="12" y="10" width="${w - 24}" height="${h - 20}" rx="10" fill="none" stroke="var(--border)" stroke-width="1" opacity="0.65"/>
      ${cornerBrackets(12, 10, w - 24, h - 20, 16, "var(--neon)")}

      <text x="34" y="31" fill="var(--muted)" font-size="11.5" font-weight="700" font-family="ui-monospace, Consolas, monospace" letter-spacing="0.09em">${esc(t("schematic.hudBanner"))}</text>
      <circle cx="${w - 208}" cy="27" r="4" fill="${analyzed ? "#34d399" : "var(--neon)"}"/>
      <text x="${w - 196}" y="31" fill="var(--text)" font-size="12" font-weight="700" font-family="ui-monospace, Consolas, monospace">${esc(modeBadge)}</text>`;

    const rx = 560;
    const routerTotal = analyzed ? report.expert_summary?.total_experts ?? 0 : "—";
    const routerSel = selectedNode === "router";
    body += `<g class="schematic-node${routerSel ? " selected" : ""}" tabindex="0" role="button" data-node-id="router" aria-label="${esc(t("schematic.node.router"))}">
      <rect x="${rx - 134}" y="44" width="268" height="48" rx="10" fill="url(#mgNodeFill)" stroke="${routerSel ? "#a78bfa" : "var(--border-strong)"}" stroke-width="${routerSel ? 2.2 : 1.5}" filter="url(#mgGlowSoft)"/>
      <text x="${rx}" y="64" text-anchor="middle" fill="var(--neon)" font-size="12" font-weight="800" letter-spacing="0.07em">${esc(t("schematic.node.router"))}</text>
      <text x="${rx}" y="82" text-anchor="middle" fill="var(--muted)" font-size="11.5" font-family="ui-monospace, Consolas, monospace">${esc(t("schematic.routerTotal", { n: routerTotal }))}</text>
    </g>
    <line x1="${rx}" y1="92" x2="${rx}" y2="114" stroke="var(--neon)" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.8"/>
    <circle cx="${rx}" cy="92" r="3" fill="var(--neon)"/>
    <circle cx="${rx}" cy="114" r="3" fill="var(--neon)"/>`;

    const yMain = 114;
    const hMain = 108;
    const cyMain = yMain + hMain / 2;

    body += flowNode("embed", 36, yMain, 178, hMain, "schematic.node.embed", "schematic.sub.embed", "embed");
    body += flowNode("ple", 248, yMain, 164, hMain, "schematic.node.ple", "schematic.sub.ple", "ple");
    body += flowNode("blocks", 446, yMain, 228, hMain, "schematic.node.blocks", "schematic.sub.blocks", "blocks");
    body += flowNode("norm", 708, yMain, 164, hMain, "schematic.node.norm", "schematic.sub.norm", "norm");
    body += flowNode("head", 906, yMain, 178, hMain, "schematic.node.head", "schematic.sub.head", "head");

    [
      [214, 246],
      [412, 444],
      [674, 706],
      [872, 904],
    ].forEach(([x1, x2]) => {
      body += `<line x1="${x1}" y1="${cyMain}" x2="${x2}" y2="${cyMain}" stroke="url(#mgPipeGrad)" stroke-width="2.6" marker-end="url(#mgArrow)"/>
        <circle cx="${x1}" cy="${cyMain}" r="3" fill="var(--neon)"/>`;
    });

    const resStroke = residualWarn ? "#fbbf24" : "var(--neon)";
    const resMarker = residualWarn ? "url(#mgArrowWarn)" : "url(#mgArrow)";
    body += `<path d="M 560 ${yMain + hMain} L 560 254 L 995 254 L 995 ${yMain + hMain + 4}" fill="none" stroke="${resStroke}" stroke-width="2" stroke-dasharray="7 5" marker-end="${resMarker}" opacity="0.85"/>
      <circle cx="560" cy="254" r="4" fill="${resStroke}"/>
      <rect x="688" y="241" width="186" height="26" rx="13" fill="var(--schem-bg)" stroke="${resStroke}" stroke-width="1.2"/>
      <text x="781" y="258" text-anchor="middle" fill="${residualWarn ? "#fbbf24" : "var(--text)"}" font-size="11.5" font-weight="700" letter-spacing="0.06em">${esc(t("schematic.node.residual"))}</text>`;

    const bandY = 288;
    const bandH = 176;
    body += `<line x1="560" y1="258" x2="560" y2="${bandY}" stroke="var(--neon2)" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.85"/>
      <circle cx="560" cy="${bandY}" r="3.5" fill="var(--neon2)"/>`;

    body += `<rect x="36" y="${bandY}" width="1048" height="${bandH}" rx="12" fill="url(#mgBandFill)" stroke="var(--border-strong)" stroke-width="1.2"/>
      <line x1="36" y1="${bandY + 34}" x2="1084" y2="${bandY + 34}" stroke="var(--border)" stroke-width="0.9"/>
      <text x="54" y="${bandY + 22}" fill="var(--neon)" font-size="11.5" font-weight="800" font-family="ui-monospace, Consolas, monospace" letter-spacing="0.07em">${esc(
        showHexBand ? t("schematic.node.experts") : t("schematic.node.denseffn"),
      )}</text>`;

    if (showHexBand) {
      const startX = 123;
      const step = 175;
      const hy = bandY + 92;
      const counts = genreCounts(report || {});
      body += `<line x1="${startX}" y1="${hy}" x2="${startX + step * 5}" y2="${hy}" stroke="var(--border)" stroke-width="1.4" stroke-dasharray="4 4" opacity="0.6"/>`;

      GENRE_ORDER.forEach((genre, i) => {
        const ex = startX + i * step;
        const cnt = analyzed ? counts[genre] || 0 : null;
        const mod = analyzed && (report?.experts || []).some((c) => c.genre === genre && c.modified);
        const col = mod ? "#fb7185" : GENRE_COLORS[genre];
        const nid = `expert-${i}`;
        const gl = window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(genre) : genre;
        const sel = selectedNode === nid;
        const countLabel = cnt == null ? "—" : t("schematic.cellsUnit", { n: cnt });
        body += `<g class="schematic-node${sel ? " selected" : ""}" tabindex="0" role="button"
          data-node-id="${nid}" data-genre="${esc(genre)}" aria-label="E${i + 1} ${esc(gl)}">
          <polygon points="${hexPoints(ex, hy, 42)}" fill="none" stroke="${col}" stroke-width="1.2" opacity="${sel ? 0.95 : 0.4}"/>
          <polygon points="${hexPoints(ex, hy, 34)}" fill="url(#mgNodeFill)" stroke="${sel ? "#a78bfa" : col}" stroke-width="${sel ? 2.8 : 2}" filter="url(#mgGlowSoft)"/>
          <text x="${ex}" y="${hy - 2}" text-anchor="middle" fill="var(--text)" font-size="15.5" font-weight="800" font-family="ui-monospace, Consolas, monospace">E${i + 1}</text>
          <text x="${ex}" y="${hy + 16}" text-anchor="middle" fill="${col}" font-size="11.5" font-weight="700">${esc(countLabel)}</text>
          <text x="${ex}" y="${bandY + 156}" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="700">${esc(gl)}</text>
        </g>`;
      });
    } else {
      const bx = 250;
      const bw = 620;
      const by = bandY + 52;
      const bh = 98;
      const sel = selectedNode === "dense";
      const layers = report?.layer_deltas?.length ?? 0;
      const blk = flow.blocks || {};
      body += `<g class="schematic-node${sel ? " selected" : ""}" tabindex="0" role="button" data-node-id="dense" data-block="blocks" aria-label="${esc(t("schematic.node.denseffn"))}">
        <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="12" fill="url(#mgNodeFill)" stroke="${sel ? "#a78bfa" : "var(--neon)"}" stroke-width="2" filter="url(#mgGlowSoft)"/>
        <text x="${bx + bw / 2}" y="${by + 30}" text-anchor="middle" fill="var(--neon)" font-size="14" font-weight="800" letter-spacing="0.08em">${esc(t("schematic.node.denseffn"))}</text>
        <text x="${bx + bw / 2}" y="${by + 56}" text-anchor="middle" fill="var(--text)" font-size="13">${esc(t("schematic.denseHint"))}</text>
        <text x="${bx + bw / 2}" y="${by + 80}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="ui-monospace, Consolas, monospace">${esc(t("schematic.layers"))}: ${layers} · ${esc(t("schematic.tensors"))}: ${esc(blk.tensor_count ?? 0)} · ${esc(shortQuant(blk.quant_summary))}</text>
      </g>`;
    }

    body += "</svg>";
    return body;
  }

  function showPopover(host, pop, nodeEl, report) {
    const rect = host.getBoundingClientRect();
    const nrect = nodeEl.getBoundingClientRect();
    const id = nodeEl.getAttribute("data-node-id") || "";
    const block = nodeEl.getAttribute("data-block");
    const genre = nodeEl.getAttribute("data-genre");
    const flow = flowById(report);
    let title = "";
    let role = "";
    let tensors = "—";
    let quant = "—";
    let status = "—";
    if (block && flow[block]) {
      const node = flow[block];
      const isEn = window.ModelGenomeI18n?.getLang() === "en";
      title = (isEn ? t(`block.${block}`) : node.label) || t(`block.${block}`) || block;
      role = isEn
        ? (node.tensor_count || 0) > 0
          ? t("drawer.summaryText", { range: node.layer_range || block, n: node.tensor_count || 0 })
          : t("drawer.summaryEmpty")
        : node.summary || "";
      tensors = String(node.tensor_count ?? "—");
      quant = node.quant_summary || "—";
      status = window.ModelGenomeI18n ? window.ModelGenomeI18n.t(`status.${node.status}`) : node.status || "clean";
    } else if (block) {
      title = t(`block.${block}`);
      role = t("schematic.emptyHint");
      status = t("schematic.mode.empty");
    } else if (genre) {
      title = window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(genre) : genre;
      const cells = (report?.experts || []).filter((c) => c.genre === genre);
      tensors = String(cells.length);
      const maxConf = cells.reduce((m, c) => Math.max(m, Number(c.confidence) || 0), 0);
      role = report ? t("schematic.maxAffinity", { value: maxConf.toFixed(3) }) : t("schematic.mode.empty");
      status = cells.some((c) => c.modified) ? t("status.modified") : t("status.clean");
    } else if (id === "router") {
      title = t("schematic.node.router");
      role = report?.expert_summary?.note || t("experts.note");
      tensors = String(report?.expert_summary?.total_experts ?? 0);
      status = Number(report?.expert_summary?.modified_count) > 0 ? t("status.warning") : t("status.clean");
    } else {
      title = id;
    }

    pop.textContent = "";
    const titleEl = document.createElement("div");
    titleEl.className = "title";
    titleEl.textContent = title;
    pop.appendChild(titleEl);
    if (role) {
      const roleEl = document.createElement("div");
      roleEl.className = "pop-role";
      roleEl.textContent = String(role).slice(0, 140);
      pop.appendChild(roleEl);
    }
    [
      ["schematic.tensors", tensors],
      ["schematic.quant", quant],
      ["schematic.status", status],
    ].forEach(([k, v]) => {
      const row = document.createElement("div");
      row.textContent = `${t(k)}: ${v}`;
      pop.appendChild(row);
    });
    const hint = document.createElement("div");
    hint.className = "muted";
    hint.textContent = t("schematic.clickHint");
    pop.appendChild(hint);

    pop.classList.add("visible");
    const pw = pop.offsetWidth || 260;
    const ph = pop.offsetHeight || 110;
    let left = nrect.left - rect.left + nrect.width / 2 - pw / 2;
    let top = nrect.top - rect.top - ph - 10;
    if (top < 6) top = nrect.bottom - rect.top + 10;
    if (left + pw > rect.width - 8) left = rect.width - pw - 8;
    if (left < 8) left = 8;
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  function hidePopover(pop) {
    pop.classList.remove("visible");
  }

  function wireSvg(svgHost, pop, report, hooks, options) {
    const svg = svgHost.querySelector("svg");
    if (!svg) return;
    svg.querySelectorAll(".schematic-node").forEach((nodeEl) => {
      nodeEl.addEventListener("mouseenter", () => showPopover(svgHost, pop, nodeEl, report));
      nodeEl.addEventListener("mouseleave", () => hidePopover(pop));
      nodeEl.addEventListener("focus", () => showPopover(svgHost, pop, nodeEl, report));
      nodeEl.addEventListener("blur", () => hidePopover(pop));
      nodeEl.addEventListener("click", () => {
        selectedNode = nodeEl.getAttribute("data-node-id") || "";
        const block = nodeEl.getAttribute("data-block");
        const genre = nodeEl.getAttribute("data-genre");
        if (block && typeof hooks.onBlockClick === "function") hooks.onBlockClick(block);
        else if (genre && typeof hooks.onGenreClick === "function") hooks.onGenreClick(genre);
        else if (typeof hooks.onExpertsClick === "function") hooks.onExpertsClick();
        render(report, options);
      });
      nodeEl.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          nodeEl.click();
        }
      });
    });
  }

  function render(report, options) {
    const hooks = options || {};
    const modeEl = document.getElementById("schematic-mode-pill");
    const svgHost = document.getElementById("schematic-main");
    const donutHost = document.getElementById("schematic-donut");
    const depthHost = document.getElementById("schematic-depth");
    const emptyEl = document.getElementById("schematic-empty");
    if (!svgHost || !donutHost || !depthHost) return;

    let modeKey = "schematic.mode.empty";
    if (loading) modeKey = "schematic.mode.loading";
    else if (report) modeKey = isMoe(report) ? "schematic.mode.moe" : "schematic.mode.dense";
    if (modeEl) modeEl.textContent = t(modeKey);
    if (emptyEl) {
      emptyEl.hidden = !!report || loading;
      emptyEl.textContent = t("schematic.emptyHint");
    }

    let popFresh = svgHost.querySelector("#schematic-popover");
    if (!popFresh) {
      popFresh = document.createElement("div");
      popFresh.id = "schematic-popover";
      popFresh.className = "schematic-popover";
      svgHost.appendChild(popFresh);
    }
    svgHost.querySelectorAll("svg").forEach((el) => el.remove());
    svgHost.insertAdjacentHTML("beforeend", renderSvg(report));
    wireSvg(svgHost, popFresh, report, hooks, options);

    const counts = genreCounts(report || {});
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    const legend = GENRE_ORDER.map((g) => {
      const label = window.ModelGenomeI18n ? window.ModelGenomeI18n.genreLabel(g) : g;
      const col = GENRE_COLORS[g];
      return `<button type="button" class="donut-row" data-donut-genre="${esc(g)}">
        <span><span class="legend-dot" style="background:${col}"></span> ${esc(label)}</span>
        <span class="mono">${counts[g]}</span>
      </button>`;
    }).join("");
    donutHost.innerHTML = `<div class="donut-wrap">
      <svg viewBox="0 0 160 160" width="136" height="136">
        ${buildDonut(counts, total, 80, 80, 60, 42)}
        <text x="80" y="76" text-anchor="middle" fill="var(--text)" font-size="22" font-weight="800" font-family="ui-monospace, Consolas, monospace">${total}</text>
        <text x="80" y="96" text-anchor="middle" fill="var(--muted)" font-size="12" font-weight="600">${esc(t("schematic.donutTotal"))}</text>
      </svg>
    </div>
    <div class="donut-legend">${legend}</div>`;

    donutHost.querySelectorAll("[data-donut-genre]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.getAttribute("data-donut-genre");
        if (g && typeof hooks.onGenreClick === "function") hooks.onGenreClick(g);
      });
    });

    const layers = report?.layer_deltas?.length ?? 0;
    const refusal = avgRefusal(report);
    const alerts = report ? alertCount(report) : 0;
    const stage = report?.analysis_stage || "—";
    depthHost.innerHTML = `<div class="kv"><span>${esc(t("schematic.layers"))}</span><span class="mono">${layers}</span></div>
      <div class="kv"><span>${esc(t("schematic.refusalAvg"))}</span><span class="mono">${refusal == null ? "—" : refusal.toFixed(3)}</span></div>
      <div class="kv"><span>${esc(t("schematic.alerts"))}</span><span class="mono ${alerts > 0 ? "danger-text" : "ok-text"}">${alerts}</span></div>
      <div class="kv"><span>${esc(t("schematic.stage"))}</span><span class="mono">${esc(stage)}</span></div>`;
  }

  window.ModelGenomeSchematic = {
    render,
    setLoading,
  };
})();
