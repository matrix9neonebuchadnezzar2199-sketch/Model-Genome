"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const START_MARK = "// === scope-ui (tests/js/scope_harness.js) ===";
const END_MARK = "// === end scope-ui ===";

function loadScopeSource() {
  const source = fs.readFileSync(path.join(__dirname, "..", "..", "web", "app.js"), "utf8");
  const start = source.indexOf(START_MARK);
  const end = source.indexOf(END_MARK);
  assert.ok(start >= 0 && end > start, "scope-ui section markers not found in app.js");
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
    $: () => null,
    lastReport: null,
    requestBusy: false,
    itext: (v) => String(v),
    ntext: (v) => String(v),
    formatBytes: (n) => `${n} B`,
    t: (key, params) => {
      if (params && params.tensors != null) return `${key}:${params.tensors}`;
      if (params && params.bytes != null) return `${key}:${params.bytes}`;
      return key;
    },
  };
  vm.createContext(context);
  vm.runInContext(loadScopeSource(), context);
  return context;
}

const cases = {
  legacyHistoryTreatedIncomplete() {
    const ctx = makeContext();
    const meta = ctx.inspectionScopeMetaFromReport({ axes: {} });
    assert.strictEqual(meta.legacy, true);
    assert.ok(ctx.inspectionScopeIsIncomplete(meta, meta.rows));
  },
  scopeRowsEscapesReasons() {
    const ctx = makeContext();
    const meta = { hasSource: true, legacy: false, fieldPresent: true };
    const rows = [{ area: "pickle_zip", state: "partial", checked: 1, total: 3, unit: "zip_member", reasons: ["<img onerror=1>"] }];
    const html = ctx.renderInspectionScopeTable(meta, rows);
    assert.ok(!html.includes("<img"));
    assert.ok(html.includes("&lt;img"));
  },
  weightComparisonNullableCosine() {
    const ctx = makeContext();
    const block = ctx.renderWeightComparisonBlock({ weight_comparison: { state: "partial", sampled_tensors: 2, eligible_tensors: 10, mean_cosine: null, cross_quantization: true, reasons: [] } });
    assert.ok(block.includes("weightComparison.title"));
    assert.ok(block.includes("—") || block.includes("weightComparison.meanCosine"));
    assert.ok(block.includes("weightComparison.noteCrossQuant"));
  },
  oldCompareMissingWeightField() {
    const ctx = makeContext();
    const block = ctx.renderWeightComparisonBlock({ path_a: "a", path_b: "b" });
    assert.ok(block.includes("weightComparison.legacyBanner"));
  },
  thetaSamplingLine() {
    const ctx = makeContext();
    const line = ctx.formatThetaSamplingLine({
      sampling: { sampled_tensors: 4, total_tensors: 100, sampled_bytes: 1024, limits: { max_bytes: 2048 } },
    });
    assert.ok(line.includes("theta.samplingLine"));
  },
  progressUnknownVsZero() {
    const ctx = makeContext();
    assert.strictEqual(
      ctx.formatInspectionScopeProgress({ checked: 0, total: null, unit: "" }),
      "inspectionScope.progressUnknown",
    );
    const zero = ctx.formatInspectionScopeProgress({ checked: 0, total: 0, unit: "template" });
    assert.strictEqual(zero, "0/0 template");
  },
  coverageIncompleteBlocksGreenState() {
    const ctx = makeContext();
    const meta = { hasSource: true, legacy: false, fieldPresent: true };
    const rows = [
      { area: "tensor_sample", state: "complete", checked: 1, total: 5, unit: "tensor_fingerprint", reasons: [] },
    ];
    assert.ok(ctx.inspectionScopeIsIncomplete(meta, rows));
    assert.strictEqual(ctx.inspectionScopeDisplayState(rows[0]), "partial");
    const html = ctx.renderInspectionScopeTable(meta, rows);
    assert.ok(html.includes("sec-pill partial"));
    assert.ok(!html.includes("sec-pill complete"));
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