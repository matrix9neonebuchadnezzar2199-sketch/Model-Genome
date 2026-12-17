"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const START_MARK = "// === supply-chain-ui (tests/js/supply_chain_harness.js) ===";
const END_MARK = "// === end supply-chain-ui ===";

function loadSupplyChainSource() {
  const source = fs.readFileSync(path.join(__dirname, "..", "..", "web", "app.js"), "utf8");
  const start = source.indexOf(START_MARK);
  const end = source.indexOf(END_MARK);
  assert.ok(start >= 0 && end > start, "supply-chain section markers not found in app.js");
  const labelStart = source.indexOf("const STATUS_LABEL");
  const escStart = source.indexOf("function escHtml");
  const depEnd = source.indexOf("function sevClass", escStart);
  assert.ok(labelStart >= 0 && escStart >= 0 && depEnd > escStart, "escHtml/status helpers not found");
  const prefix = source.slice(labelStart, start);
  const deps = source.slice(escStart, depEnd);
  return `${prefix}${deps}${source.slice(start, end)}\n`;
}

function makeContext() {
  const context = {
    t: (key, params) => {
      if (params && params.n != null) return `${key}:${params.n}`;
      return key;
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