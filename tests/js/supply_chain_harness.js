"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const START_MARK = "// === supply-chain-ui (tests/js/supply_chain_harness.js) ===";
const END_MARK = "// === end supply-chain-ui ===";

const TOK_GGUF_METADATA_URL = "gguf:metadata rule=metadata_url";
const TOK_GGUF_METADATA_KEY = "gguf:metadata rule=metadata_key";
const TOK_ST_METADATA_KEY = "safetensors:metadata rule=metadata_key";
const TOK_LEGACY_METADATA_RISK = "gguf:metadata rule=metadata_risk";

function loadSupplyChainSource() {
  const source = fs.readFileSync(path.join(__dirname, "..", "..", "web", "app.js"), "utf8");
  const start = source.indexOf(START_MARK);
  const end = source.indexOf(END_MARK);
  assert.ok(start >= 0 && end > start, "supply-chain section markers not found in app.js");
  assert.ok(source.includes(`"${TOK_GGUF_METADATA_URL}"`), "fixed GGUF metadata_url token missing in app.js");
  const labelStart = source.indexOf("const STATUS_LABEL");
  const escStart = source.indexOf("function escHtml");
  const depEnd = source.indexOf("function sevClass", escStart);
  assert.ok(labelStart >= 0 && escStart >= 0 && depEnd > escStart, "escHtml/status helpers not found");
  const prefix = source.slice(labelStart, start);
  const deps = source.slice(escStart, depEnd);
  return `${prefix}${deps}${source.slice(start, end)}\n`;
}

function jaDictEntry(key) {
  const raw = fs.readFileSync(path.join(__dirname, "..", "..", "web", "i18n.js"), "utf8");
  const jaStart = raw.indexOf("ja: {");
  const jaEnd = raw.indexOf("\n    en: {");
  const slice = raw.slice(jaStart, jaEnd);
  const escaped = key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(`"${escaped}": "((?:\\\\.|[^"\\\\])*)"`);
  const hit = slice.match(re);
  assert.ok(hit, `missing ja i18n key ${key}`);
  return JSON.parse(`"${hit[1]}"`);
}

function makeContext() {
  const messages = new Map();
  const context = {
    t: (key) => {
      if (messages.has(key)) return messages.get(key);
      if (
        key.startsWith("supplyChain.reason.") ||
        key.startsWith("supplyChain.remediation.") ||
        key.startsWith("supplyChain.intro") ||
        key.startsWith("supplyChain.legacy")
      ) {
        return `[${key}]`;
      }
      return key;
    },
    setMessage(key, text) {
      messages.set(key, text);
    },
  };
  vm.createContext(context);
  vm.runInContext(loadSupplyChainSource(), context);
  return context;
}

function makeContextJa() {
  const context = {
    t: (key, params) => {
      try {
        let text = jaDictEntry(key);
        if (params && params.n != null) text = text.replace(/\{n\}/g, String(params.n));
        return text;
      } catch {
        return key;
      }
    },
  };
  vm.createContext(context);
  vm.runInContext(loadSupplyChainSource(), context);
  return context;
}

const cases = {
  normalizeAlwaysNine() {
    const ctx = makeContext();
    const rows = ctx.normalizeSupplyChainRows([{ id: "jinja", status: "flagged", evidence: ["x"] }]);
    assert.strictEqual(rows.length, 9);
    assert.strictEqual(rows[1].id, "jinja");
    assert.strictEqual(rows[1].status, "flagged");
    assert.strictEqual(rows[0].status, "unavailable");
  },
  oldReportMissingField() {
    const ctx = makeContext();
    const rows = ctx.normalizeSupplyChainRows(undefined);
    assert.strictEqual(rows.length, 9);
    assert.ok(rows.every((row) => row.status === "unavailable"));
  },
  escapesEvidence() {
    const ctx = makeContext();
    const html = ctx.renderSupplyChainTable(
      ctx.normalizeSupplyChainRows([
        { id: "metadata", status: "clear", evidence: ["<script>alert(1)</script>"] },
      ]),
      "single",
      { empty: false },
    );
    assert.ok(!html.includes("<script>"));
    assert.ok(html.includes("&lt;script&gt;"));
  },
  reviewCountIncludesFlagged() {
    const ctx = makeContext();
    const rows = ctx.normalizeSupplyChainRows([{ id: "agent", status: "flagged", evidence: [] }]);
    assert.strictEqual(ctx.supplyChainReviewCount(rows), 1);
    assert.strictEqual(ctx.supplyChainNeedsReview(rows), true);
  },
  compareCaptionMentionsReference() {
    const ctx = makeContext();
    const html = ctx.renderSupplyChainTable(ctx.normalizeSupplyChainRows([]), "compare", { empty: false });
    assert.ok(html.includes("supplyChain.hintCompare"));
  },
  baselineHintOnSingleOnly() {
    const ctx = makeContext();
    const single = ctx.renderSupplyChainTable(ctx.normalizeSupplyChainRows([]), "single", { empty: false });
    const compare = ctx.renderSupplyChainTable(ctx.normalizeSupplyChainRows([]), "compare", { empty: false });
    assert.ok(single.includes("supplyChain.baselineHint"));
    assert.ok(!compare.includes("supplyChain.baselineHint"));
  },
  introAndGuidanceColumn() {
    const ctx = makeContext();
    const html = ctx.renderSupplyChainIntro(ctx.normalizeSupplyChainRows([]), true);
    assert.ok(html.includes("supplyChain.introLead"));
    const table = ctx.renderSupplyChainTable(
      ctx.normalizeSupplyChainRows([{ id: "jinja", status: "flagged", evidence: ["x"] }]),
      "single",
      { empty: false },
    );
    assert.ok(table.includes("supplyChain.col.reason"));
    assert.ok(table.includes("supplyChain.col.remediation"));
    assert.ok(table.includes("supply-chain-guidance"));
  },
  evidenceFoldAndMetadataTokensJa() {
    const ctx = makeContextJa();
    const urlMsg = jaDictEntry("supplyChain.reason.metadataUrl");
    const keyMsg = jaDictEntry("supplyChain.reason.metadataKey");
    const legacyMsg = jaDictEntry("supplyChain.legacyMetadataReason");
    const html = ctx.renderSupplyChainTable(
      ctx.normalizeSupplyChainRows([
        { id: "metadata", status: "flagged", evidence: [TOK_GGUF_METADATA_URL, TOK_GGUF_METADATA_KEY] },
      ]),
      "single",
      { empty: false },
    );
    assert.ok(html.includes("supply-chain-evidence-fold"));
    const reason = ctx.supplyChainRowReasonText(
      { id: "metadata", status: "flagged", evidence: [TOK_GGUF_METADATA_URL, TOK_GGUF_METADATA_KEY] },
      "single",
    );
    assert.ok(reason.includes(urlMsg));
    assert.ok(reason.includes(keyMsg));
    const legacyReason = ctx.supplyChainRowReasonText(
      { id: "metadata", status: "flagged", evidence: [TOK_LEGACY_METADATA_RISK] },
      "single",
    );
    assert.strictEqual(legacyReason, legacyMsg);
    assert.ok(
      ctx
        .supplyChainRowRemediationText(
          { id: "metadata", status: "flagged", evidence: [TOK_LEGACY_METADATA_RISK] },
          "single",
        )
        .includes(jaDictEntry("supplyChain.remediation.reinspect")),
    );
  },
  safetensorsKeyOnlyNoUrlMessage() {
    const ctx = makeContextJa();
    const keyMsg = jaDictEntry("supplyChain.reason.metadataKey");
    const urlMsg = jaDictEntry("supplyChain.reason.metadataUrl");
    const reason = ctx.supplyChainRowReasonText(
      { id: "metadata", status: "flagged", evidence: [TOK_ST_METADATA_KEY] },
      "single",
    );
    assert.ok(reason.includes(keyMsg));
    assert.ok(!reason.includes(urlMsg));
  },
  baselineNotComparedLabel() {
    const ctx = makeContextJa();
    const label = jaDictEntry("status.not_compared");
    const html = ctx.renderSupplyChainTable(
      ctx.normalizeSupplyChainRows([{ id: "baseline", status: "unavailable", evidence: [] }]),
      "single",
      { empty: false },
    );
    assert.ok(html.includes(label));
  },
  modelfileAbsentCopy() {
    const ctx = makeContextJa();
    const reason = ctx.supplyChainRowReasonText(
      {
        id: "modelfile",
        status: "not_applicable",
        evidence: ["Modelfile status=absent"],
      },
      "single",
    );
    assert.strictEqual(reason, jaDictEntry("supplyChain.reason.modelfile.absent"));
  },
  escapesEvidenceInDetails() {
    const ctx = makeContext();
    const html = ctx.supplyChainEvidenceHtml(["<img onerror=1>"]);
    assert.ok(html.includes("&lt;img"));
    assert.ok(!html.includes("<img onerror"));
  },
};

(async () => {
  const only = process.argv[2];
  const names = only ? [only] : Object.keys(cases);
  for (const name of names) {
    await cases[name]();
    console.log(`ok ${name}`);
  }
})().catch((err) => {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
});