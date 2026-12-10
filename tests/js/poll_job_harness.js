// Stage 2 ポーリングの挙動テスト。app.js の該当区間だけを vm で評価し、DOM と fetch を差し替える。
"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const START_MARK = "const JOB_POLL_INTERVAL_MS";
const END_MARK = "async function startDeepAnalyze";

function loadPollSource() {
  const source = fs.readFileSync(path.join(__dirname, "..", "..", "web", "app.js"), "utf8");
  const start = source.indexOf(START_MARK);
  const end = source.indexOf(END_MARK);
  assert.ok(start >= 0 && end > start, "poll section markers not found in app.js");
  const helperEnd = source.indexOf("function t(");
  const helper = helperEnd > 0 ? source.slice(0, helperEnd) : "";
  return helper + source.slice(start, end);
}

function makeElement() {
  const classes = new Set();
  return {
    textContent: "",
    hidden: true,
    value: "",
    style: {},
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      toggle: (name, on) => {
        const enabled = on === undefined ? !classes.has(name) : on;
        if (enabled) classes.add(name);
        else classes.delete(name);
        return enabled;
      },
      contains: (name) => classes.has(name),
    },
  };
}

function makeContext(responses) {
  const elements = {};
  const calls = { fetch: [], renderReport: 0, renderCompare: 0, history: 0 };
  const context = {
    // 描画失敗ケースは console.error を意図的に出す。テスト出力には載せない。
    console: { ...console, error: () => {}, warn: () => {} },
    setTimeout: (fn, ms) => setTimeout(fn, Math.min(ms, 5)),
    clearTimeout,
    $: (id) => {
      if (!elements[id]) elements[id] = makeElement();
      return elements[id];
    },
    t: (key, params) => (params ? `${key}${JSON.stringify(params)}` : key),
    ntext: (value) => String(value),
    errorDetail: (payload, fallback) => (payload && payload.detail) || fallback,
    readBody: async (res) => res._body,
    renderReport: () => {
      calls.renderReport += 1;
    },
    renderCompare: () => {
      calls.renderCompare += 1;
    },
    loadHistoryList: () => {
      calls.history += 1;
    },
    fetch: async (url) => {
      calls.fetch.push(url);
      const next = responses.length ? responses.shift() : { status: 200, body: { status: "running" } };
      if (next === "throw") throw new Error("network down");
      return { ok: next.status < 400, status: next.status, _body: next.body };
    },
  };
  vm.createContext(context);
  vm.runInContext(`let activeJobId = null; let jobPollTimer = null;\n${loadPollSource()}\n` +
    "globalThis.__state = () => ({ activeJobId, jobPollTimer });\n" +
    "globalThis.viewGeneration = viewGeneration;", context);
  return { context, elements, calls };
}

async function waitFor(predicate, label) {
  const deadline = Date.now() + 3000;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error(`timeout waiting for ${label}`);
}

const ok = (body) => ({ status: 200, body });

const cases = {
  async retriesTransientFailures() {
    const { context, calls } = makeContext(["throw", { status: 500, body: {} }, "throw", ok({ status: "running" }), ok({ status: "completed", result: { x: 1 } })]);
    let done = 0;
    await context.pollJob("j1", () => {
      done += 1;
    });
    await waitFor(() => done === 1, "completion after transient failures");
    assert.strictEqual(context.__state().jobPollTimer, null);
    assert.strictEqual(calls.fetch.length, 5);
  },
  async stopsAfterFiveFailures() {
    const { context, elements } = makeContext(["throw", "throw", "throw", "throw", "throw", ok({ status: "completed", result: {} })]);
    let done = 0;
    await context.pollJob("j2", () => {
      done += 1;
    });
    await waitFor(() => context.__state().activeJobId === null, "give up after 5 failures");
    assert.strictEqual(done, 0);
    assert.strictEqual(elements.status.textContent, "job.pollError");
    assert.ok(elements.status.classList.contains("error"));
    assert.strictEqual(context.__state().jobPollTimer, null);
  },
  async noTimerWhenFirstTickFinishes() {
    const { context, calls } = makeContext([ok({ status: "cancelled" })]);
    await context.pollJob("j3", () => {});
    const state = context.__state();
    assert.strictEqual(state.jobPollTimer, null, "timer must not be scheduled after a terminal first tick");
    assert.strictEqual(state.activeJobId, null);
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.strictEqual(calls.fetch.length, 1, "no further polling");
  },
  async renderErrorIsNotPollError() {
    const { context, elements } = makeContext([ok({ status: "completed", result: {} })]);
    await context.pollJob("j4", () => {
      throw new Error("render boom");
    });
    assert.strictEqual(elements.status.textContent, "job.renderFailed");
    assert.strictEqual(context.__state().jobPollTimer, null);
  },
  async notFoundStopsImmediately() {
    const { context, elements, calls } = makeContext([{ status: 404, body: { detail: "job not found" } }]);
    await context.pollJob("j5", () => {});
    assert.strictEqual(elements.status.textContent, "job.notFound");
    assert.strictEqual(calls.fetch.length, 1);
  },
  async staleResultDoesNotOverwrite() {
    const { context, elements, calls } = makeContext([]);
    context.$("path-input").value = "B.gguf";
    const generation = context.viewGeneration.report;
    context.finishDeepAnalyze({}, generation, "A.gguf");
    assert.strictEqual(calls.renderReport, 0, "different path must not be rendered");
    context.$("path-input").value = "A.gguf";
    context.viewGeneration.report += 1;
    context.finishDeepAnalyze({}, generation, "A.gguf");
    assert.strictEqual(calls.renderReport, 0, "newer view generation must not be overwritten");
    assert.ok(elements.status.textContent.includes("job.staleResult"));
    assert.strictEqual(calls.history, 2);
    context.finishDeepAnalyze({}, context.viewGeneration.report, "A.gguf");
    assert.strictEqual(calls.renderReport, 1);
  },
  async resumeReconnectsToRunningJob() {
    const { context, calls } = makeContext([
      ok({ jobs: [{ job_id: "old", status: "completed", kind: "deep_analyze", target_paths: ["Z.gguf"] }, { job_id: "live", status: "running", kind: "deep_analyze", target_paths: ["A.gguf"] }] }),
      ok({ status: "completed", result: {} }),
    ]);
    await context.resumeActiveJob();
    assert.ok(calls.fetch[1].endsWith("/api/jobs/live"));
    assert.strictEqual(context.$("path-input").value, "A.gguf");
    assert.strictEqual(calls.renderReport, 1);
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
