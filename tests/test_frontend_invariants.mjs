// 只需 Node 标准库。用真实 ESM、事件监听器和可控的网络完成顺序驱动各视图。
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";

const web = new URL("../launcher/web/", import.meta.url);
const sources = new Map();
for (const file of readdirSync(web).filter((f) => f.endsWith(".js")).sort()) {
  const source = readFileSync(new URL(file, web), "utf8");
  // 通过 stdin 指定 ESM，兼容没有 package.json、默认按 CommonJS 解释 .js 的 Node。
  const result = spawnSync(process.execPath, ["--check", "--input-type=module"], {
    input: source, encoding: "utf8", windowsHide: true,
  });
  if (result.error) throw result.error;
  assert.equal(result.status, 0, "launcher/web/" + file + "\n" + result.stderr);
  sources.set(file, source);
}
console.log("前端语法检查通过，共 " + sources.size + " 个文件");

const tick = () => new Promise((resolve) => setImmediate(resolve));
function deferred() {
  let resolve, reject;
  const promise = new Promise((ok, fail) => { resolve = ok; reject = fail; });
  return { promise, resolve, reject };
}

class Classes extends Set {
  add(...names) { for (const name of names) super.add(name); }
  remove(...names) { for (const name of names) this.delete(name); }
  contains(name) { return this.has(name); }
  toggle(name, force = !this.has(name)) {
    if (force) this.add(name);
    else this.delete(name);
    return force;
  }
}

// 不做 HTML 布局。每个视图持有自己的控件和监听器，真实注册事件驱动状态变化。
class Control {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this.nodes = new Map();
    this.listeners = new Map();
    this.pointers = new Set();
    this.attributes = new Map();
    this.dataset = {};
    this.style = { setProperty() {}, removeProperty() {} };
    this.classList = new Classes();
    this.children = [];
    this.options = this.children;
    this.value = this.innerHTML = this.textContent = "";
    this.disabled = this.checked = this.readOnly = false;
    this.scrollTop = this.scrollLeft = this.currentTime = 0;
    this.clientWidth = this.scrollWidth = 640;
    this.clientHeight = this.scrollHeight = 168;
    this.paused = true;
  }
  querySelector(selector) {
    if (!this.nodes.has(selector)) {
      const node = new Control();
      if (selector.startsWith("#")) node.id = selector.slice(1);
      node.parentElement = this;
      this.nodes.set(selector, node);
    }
    return this.nodes.get(selector);
  }
  querySelectorAll() { return []; }
  getElementById(id) { return this.querySelector("#" + id); }
  createElement(tag) { return new Control(tag); }
  appendChild(child) {
    this.children.push(child);
    child.parentElement = this;
    return child;
  }
  insertBefore(child, before) {
    if (!before) return this.appendChild(child);
    this.children.splice(this.children.indexOf(before), 0, child);
    child.parentElement = this;
    return child;
  }
  remove() {
    const list = this.parentElement?.children;
    if (list?.includes(this)) list.splice(list.indexOf(this), 1);
  }
  contains(node) { return node === this || this.children.includes(node); }
  closest(selector) {
    if (selector === "[data-spk]" && this.dataset.spk != null) return this;
    return null;
  }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) { this.listeners.get(type)?.delete(fn); }
  fire(type, fields = {}) {
    const handlers = [...(this.listeners.get(type) || [])];
    assert.ok(handlers.length, (this.id || this.tagName) + " 未绑定 " + type);
    const event = { type, target: this, currentTarget: this, preventDefault() {}, stopPropagation() {}, ...fields };
    return Promise.all(handlers.map((fn) => fn(event)));
  }
  setPointerCapture(id) { this.pointers.add(id); }
  releasePointerCapture(id) { this.pointers.delete(id); }
  hasPointerCapture(id) { return this.pointers.has(id); }
  getContext() { return {}; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 640, height: 168 }; }
  focus() { document.activeElement = this; }
  blur() { document.activeElement = null; }
  pause() { this.paused = true; }
  async play() { this.paused = false; }
  load() {}
}

const unexpected = [];
function unexpectedRequest(path) {
  unexpected.push(path);
  throw new Error("意外请求 " + path);
}
globalThis.fetch = async (path) => unexpectedRequest(path);
globalThis.Audio = Control;
globalThis.document = Object.assign(new Control(), {
  activeElement: null, documentElement: new Control(), body: new Control(),
});
let timer = 0;
globalThis.window = Object.assign(new Control(), {
  location: { search: "" }, devicePixelRatio: 1,
  // 不靠真实计时器等待自动保存。测试由用户操作触发真实的 flushPendingSave。
  setTimeout: () => ++timer, clearTimeout() {},
  requestAnimationFrame: () => ++timer, cancelAnimationFrame() {},
});

// 在内存中重定向相对 import，给控制器增加私有状态和操作的测试入口。
// 除应用自启动外，保留原始模块的全部逻辑。接口移动时明确指出失效的接入点。
function moduleUrl(file, edits = []) {
  let source = sources.get(file);
  assert.ok(source, "缺少 launcher/web/" + file);
  for (const [anchor, replacement] of edits) {
    assert.equal(source.split(anchor).length, 2, file + " 中需要唯一的接入点 " + anchor);
    source = source.replace(anchor, () => replacement);
  }
  return "data:text/javascript;base64," +
    Buffer.from(source + "\n//# sourceURL=launcher/web/" + file + "\n").toString("base64");
}
const waveUrl = moduleUrl("waveform.js");
const { WaveformDeck } = await import(waveUrl);
// 只隔离像素绘制和尺寸观测，保留音频加载、拖动、事件捕获和切句逻辑。
Object.assign(WaveformDeck.prototype, {
  render() {}, _refreshColors() {}, _bindResize() {}, syncSize() { return true; },
});
const reviewUrl = moduleUrl("review.js", [
  ['"./waveform.js"', JSON.stringify(waveUrl)],
  ["    saveReview: () => {",
    "    state, deck, loadBatchDetail, selectSegment, stepSegment, applyDecision, undoLast,\n" +
    "    splitCurrentSegment, triggerBatchStt, setCurrentSeed, exportSelectedSeeds,\n" +
    "    openLlmCorrectionModal, openCorpusMergeModal,\n    saveReview: () => {"],
]);
const extractUrl = moduleUrl("extract.js", [
  ["    handleNativeDrop,\n    getDropHint,", "    state, handleNativeDrop,\n    getDropHint,"],
]);
const settingsUrl = moduleUrl("settings.js");
const app = await import(moduleUrl("app.js", [
  ['"./review.js"', JSON.stringify(reviewUrl)],
  ['"./extract.js"', JSON.stringify(extractUrl)],
  ['"./settings.js"', JSON.stringify(settingsUrl)],
  ["\nboot();", "\nexport { _ctx, _wireBootstrapReconnect, EventBus };"],
]));
const { initReviewView } = await import(reviewUrl);
const { initExtractView } = await import(extractUrl);
const { initSettingsView, openRuntimeSwitchModal } = await import(settingsUrl);

function modalHost() {
  return {
    locks: [],
    open(options) {
      const body = new Control();
      body.innerHTML = options.bodyHtml || "";
      this.options = options;
      this.handle = {
        body, footer: new Control(), close: () => options.onClose?.(),
        setLocked: (value) => this.locks.push(value),
      };
      options.onMount?.(this.handle);
      return this.handle;
    },
  };
}

const peaks = () => ({ peaks: [], duration: 3, sample_rate: 16000, channels: 1 });
function harness() {
  const root = new Control();
  const messages = [];
  const calls = [];
  const routes = new Map([
    ["GET /api/jobs/state", () => ({})],
    ["GET /api/themes", () => []],
    ["GET /api/batches", () => [{ name: "A", accepted_count: 3 }]],
    ["GET /api/waveform", peaks],
    ["POST /api/media/probe", ({ paths }) => paths.map((path) => ({ path }))],
    ["POST /api/batches/A/review", () => ({})],
    ["POST /api/batches/A/seeds", () => ({})],
  ]);
  async function request(method, path, body) {
    const key = method + " " + path.split("?")[0];
    calls.push({ key, body });
    if (!routes.has(key)) return unexpectedRequest(key);
    return routes.get(key)(body);
  }
  const ctx = {
    ...app._ctx,
    store: {
      ...app.store, bootstrap: {}, activeView: "extract",
      settings: {
        ...app.store.settings, export_sample_rate: 16000,
        llm_base_url: "https://offline.invalid", llm_model: "test", llm_api_key_set: true,
      },
    },
    api: {
      get: (path) => request("GET", path),
      post: (path, data) => request("POST", path, data),
    },
    bus: new app.EventBus(),
    modal: modalHost(),
    toast: Object.fromEntries(["success", "error", "info", "warn"].map((level) =>
      [level, (message) => messages.push({ level, message })])),
  };
  return {
    root, ctx, routes, messages, $: (id) => root.getElementById(id),
    requests: (key) => calls.filter((item) => item.key === key).map((item) => item.body),
  };
}

function review() {
  const h = harness();
  h.ctx.store.activeView = "review";
  const view = initReviewView(h.root, h.ctx);
  const segments = [1, 2, 3].map((ordinal) => ({
    ordinal, filename: ordinal + ".wav", path: "A/" + ordinal + ".wav", duration: 3,
    relative: ordinal + ".wav", text: "台词" + ordinal, speaker_label: "Alice", row: {},
    is_seed: true, seed_auto: true,
  }));
  const speakers = [{ speaker_label: "Alice" }, { speaker_label: "Empty" }];
  Object.assign(view.state, {
    currentBatch: "A", filteredIndices: [0, 1, 2], currentSegIndex: 0,
    activeSpeaker: "Alice", filter: "all", sort: "ordinal",
    detail: { name: "A", segments, speakers, reviews: {}, manifest: {}, seed_overrides: {} },
  });
  h.$("rev-batch-sel").value = "A";
  const edit = async (text) => {
    const input = h.$("rev-transcript");
    input.value = text;
    await input.fire("input");
  };
  return { ...h, ...view, edit };
}

let passed = 0;
async function check(name, run) {
  const logError = console.error;
  const errors = [];
  // EventBus.emit 会捕获监听器异常并输出到控制台，不能把这种情况记作通过。
  console.error = (...args) => { errors.push(args); logError(...args); };
  try {
    await run();
    await tick();
    assert.deepEqual(errors, [], "事件处理异常");
    assert.deepEqual(unexpected, [], "模拟 API 未覆盖的请求 " + unexpected.join(", "));
    passed++;
    console.log("  PASS " + name);
  } catch (err) {
    logError("  FAIL " + name);
    throw err;
  } finally {
    console.error = logError;
  }
}

const reviewPost = "POST /api/batches/A/review";
function assertLocked(h, locked) {
  assert.equal(h.$("rev-batch-sel").disabled, locked);
  assert.equal(h.$("tp-next").disabled, locked);
  assert.equal(h.$("rev-transcript").readOnly, locked);
  assert.equal(h.deck._interactionLocked, locked);
}

await check("P1-11/12 保存失败留在原批次，重试切批期间冻结编辑", async () => {
  const h = review();
  const select = h.$("rev-batch-sel");
  await h.edit("必须保留的人工稿");
  const save = deferred();
  h.routes.set(reviewPost, () => save.promise);
  select.value = "B";
  const failed = h.loadBatchDetail("B");
  await tick();
  assertLocked(h, true);
  assert.equal(h.requests(reviewPost).length, 1);
  save.reject(new Error("保存失败"));
  assert.equal(await failed, false);
  assert.equal(select.value, "A");
  assert.equal(h.state.currentBatch, "A");
  assert.deepEqual(h.requests("GET /api/batches/B"), []);
  assert.equal(h.state.reviews[1].revised_text, "必须保留的人工稿");
  assert.ok(h.state.pendingManualTextOrds.has(1));
  assertLocked(h, false);

  const detail = deferred();
  h.routes.set(reviewPost, () => ({}));
  h.routes.set("GET /api/batches/B", () => detail.promise);
  select.value = "B";
  const retry = h.loadBatchDetail("B");
  await tick();
  assert.deepEqual(h.requests(reviewPost)[1].manual_text_ordinals, [1]);
  assert.equal(h.requests("GET /api/batches/B").length, 1);
  assert.equal(h.state.batchSwitching, true);
  assertLocked(h, true);
  await h.edit("在途输入");
  await h.applyDecision("wrong");
  h.stepSegment(1);
  assert.equal(h.state.currentSegIndex, 0);
  assert.equal(h.state.reviews[1].revised_text, "必须保留的人工稿");
  assert.equal(h.state.reviews[1].label, undefined);
  detail.resolve({ name: "B", segments: [], speakers: [], reviews: {}, manifest: {}, seed_overrides: {} });
  assert.equal(await retry, true, JSON.stringify(h.messages));
  assert.equal(h.state.currentBatch, "B");
  assert.equal(select.value, "B");
  assert.equal(h.state.batchSwitching, false);
  assertLocked(h, false);
});

await check("P1-13 LLM 只合并未冲突的文本，撤销只还原实际采纳的句子", async () => {
  const h = review();
  const { state, ctx } = h;
  state.reviews[2] = {
    ordinal: 2, filename: "2.wav", label: "partial", partial_text: "识别稿",
    partial_intervals: [[0.2, 0.6]], notes: "原批注",
  };
  const endpoint = "POST /api/batches/A/llm-correct";
  h.routes.set(endpoint, () => ({ started: true }));
  h.openLlmCorrectionModal();
  const modal = ctx.modal;
  const start = modal.options.footerButtons.find((button) => button.id === "llm-start-btn");
  await start.onClick({ ...modal.handle, button: new Control("button") });
  assert.deepEqual(h.requests(endpoint), [{ scope: "all" }]);
  await h.edit("新手工修改");
  state.reviews[2].notes = "纠偏期间新批注";
  const before = { ...state.reviews[2] };
  ctx.bus.emit("llm_correction_progress", {
    status: "complete",
    result: {
      updated_count: 2,
      reviews: {
        1: { ordinal: 1, filename: "1.wav", revised_text: "过期服务端修改" },
        2: { ordinal: 2, filename: "2.wav", label: "partial", partial_text: "残句纠偏稿", notes: "原批注" },
      },
    },
  });
  assert.equal(state.reviews[1].revised_text, "新手工修改");
  assert.deepEqual(state.reviews[2], { ...before, partial_text: "残句纠偏稿" });
  const action = state.undoStack[state.undoStack.length - 1];
  assert.equal(action.kind, "review");
  assert.deepEqual(action.snapshot, { 2: before });
  await h.undoLast();
  assert.equal(state.reviews[1].revised_text, "新手工修改");
  assert.deepEqual(state.reviews[2], before);
  assert.deepEqual(state.detail.reviews, state.reviews);
});

await check("P1-14/P2-41 切分前锁定导航和参数，按实际 STT 队列提示", async () => {
  const h = review();
  const save = deferred();
  const endpoint = "POST /api/batches/A/segments/split";
  let queued = 0;
  h.routes.set(reviewPost, () => save.promise);
  h.routes.set(endpoint, () => ({ created_ordinals: [1, 2], stt_queued: queued }));
  Object.assign(h.deck, { duration: 3, _playheadSec: 1.23456, leftDelta: 0.1, rightDelta: -0.2 });
  await h.edit("切分前草稿");
  const splitting = h.splitCurrentSegment();
  await tick();
  assert.equal(h.requests(reviewPost).length, 1);
  assert.equal(h.requests(endpoint).length, 0);
  assert.equal(h.state.segmentOpBusy, true);
  assertLocked(h, true);
  h.stepSegment(1);
  h.selectSegment(2);
  assert.equal(h.state.currentSegIndex, 0);
  assert.equal(await h.loadBatchDetail("B"), false);
  Object.assign(h.deck, { _playheadSec: 2.5, leftDelta: 0, rightDelta: 0 });
  save.resolve({});
  await splitting;
  assert.deepEqual(h.requests(endpoint), [
    { ordinal: 1, split_time: 1.2346, start_adjust: 0.1, end_adjust: -0.2 },
  ]);
  assert.equal(h.state.segmentOpBusy, false);
  assertLocked(h, false);
  const successes = () => h.messages.filter((m) => m.level === "success" && m.message.includes("切分"));
  assert.equal(successes().length, 1);
  assert.doesNotMatch(successes()[0].message, /后台|识别/);
  queued = 2;
  await h.splitCurrentSegment();
  assert.equal(successes().length, 2);
  assert.match(successes()[1].message, /后台.*识别/);
});

await check("P1-15 SSE 重连合并并发请求，已结束任务只解锁一次", async () => {
  const h = harness();
  const { bus, api, store } = app;
  const snapshot = deferred();
  const paths = [];
  const originalGet = api.get;
  api.get = async (path) => { paths.push(path); return snapshot.promise; };
  Object.assign(store, {
    activeView: "extract", viewsReady: true,
    bootstrap: { tasks: { runtime_progress: { status: "running", progress: 0.25 } } },
  });
  app._wireBootstrapReconnect();
  const { modal, toast } = h.ctx;
  openRuntimeSwitchModal({ ...app._ctx, modal, toast });
  const confirm = modal.handle.footer.querySelector("#rt-confirm-btn");
  assert.ok(modal.options.busyGuard());
  assert.equal(confirm.disabled, true);
  bus.emit("sse:open", { reconnect: false });
  assert.deepEqual(paths, []);
  bus.emit("sse:open", { reconnect: true });
  bus.emit("sse:open", { reconnect: true });
  assert.deepEqual(paths, ["/api/bootstrap/state"]);
  snapshot.resolve({ status: "ready", tasks: { runtime_progress: { status: "idle" } } });
  await tick();
  assert.equal(store.bootstrap.tasks.runtime_progress.status, "idle");
  assert.equal(modal.options.busyGuard(), false);
  assert.equal(confirm.disabled, false);
  bus.emit("sse:open", { reconnect: true });
  await tick();
  assert.deepEqual(paths, ["/api/bootstrap/state", "/api/bootstrap/state"]);
  assert.deepEqual(modal.locks, [true, false]);
  modal.handle.close();
  api.get = originalGet;
});

await check("P1-16/P2-39 正斜杠同名视频按目录匹配，定点拖放优先绑定指定行", async () => {
  const h = harness();
  const view = initExtractView(h.root, h.ctx);
  const selected = () => view.state.targets.map((item) => item.selectedSub);
  await view.handleNativeDrop(["C:/a/ep.mkv", "C:/b/ep.mkv"], { zone: "targets" });
  await tick();
  assert.deepEqual(selected(), ["none", "none"]);
  await view.handleNativeDrop(["C:/b/ep.ja.srt"], { zone: "targets" });
  assert.deepEqual(selected(), ["none", "ext:C:/b/ep.ja.srt"]);
  await view.handleNativeDrop(["C:/b/ep.ass"], { zone: "targets", targetIdx: 0 });
  assert.deepEqual(selected(), ["ext:C:/b/ep.ass", "ext:C:/b/ep.ja.srt"]);
});

await check("P2-34 切句取消波形拖拽，旧指针抬起不能修改新句", async () => {
  const canvas = new Control("canvas");
  const changes = [];
  const deck = new WaveformDeck(canvas, new Control(), {
    getMediaUrl: (path) => path, fetchPeaks: async () => peaks(),
    onIntervalsChange: (intervals) => changes.push(intervals),
  });
  await deck.load({ path: "first.wav", durationHint: 3 });
  const pointer = { pointerId: 7, button: 0, clientY: 50, clientX: 120 };
  await canvas.fire("pointerdown", pointer);
  await canvas.fire("pointermove", { ...pointer, clientX: 300, buttons: 1 });
  assert.equal(deck._dragKind, "select");
  assert.ok(canvas.hasPointerCapture(7));
  await deck.load({ path: "next.wav", durationHint: 3, intervals: [[2, 2.5]] });
  assert.equal(deck._dragKind, null);
  assert.equal(canvas.hasPointerCapture(7), false);
  await canvas.fire("pointerup", { ...pointer, clientX: 400 });
  assert.deepEqual(changes, []);
  assert.deepEqual(deck.intervals, [[2, 2.5]]);
});

await check("P2-35/36 补跑 STT 限定当前角色，空角色清除原有选择", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 0, ordinals: [] }));
  await h.triggerBatchStt("missing_target");
  h.state.activeSpeaker = "__remaining__";
  await h.triggerBatchStt("missing_target");
  assert.deepEqual(h.requests(endpoint), [
    { scope: "missing_target", speaker: "Alice" }, { scope: "missing_target" },
  ]);
  h.state.activeSpeaker = "Alice";
  await h.deck.load({ path: "A/1.wav", durationHint: 3 });
  const empty = new Control("button");
  empty.dataset.spk = "Empty";
  await h.$("rev-speaker-capsules").fire("click", { target: empty });
  assert.equal(h.state.activeSpeaker, "Empty");
  assert.deepEqual(h.state.filteredIndices, []);
  assert.equal(h.state.currentSegIndex, -1);
  assert.equal(h.deck.path, "");
});

await check("P2-37/38 已选种子取消后只前进一条，导出须等待草稿保存成功", async () => {
  const h = review();
  Object.assign(h.state, { filter: "seeds", seedMode: true });
  h.$("rev-autonext-chk").checked = true;
  h.setCurrentSeed(false);
  assert.deepEqual(h.state.filteredIndices, [1, 2]);
  assert.equal(h.state.currentSegIndex, 1);
  await h.edit("更新第二句");
  const save = deferred();
  const endpoint = "POST /api/batches/A/speakers/export-seeds";
  h.routes.set(reviewPost, () => save.promise);
  h.routes.set(endpoint, () => ({ count: 2 }));
  const pending = h.exportSelectedSeeds();
  await tick();
  assert.deepEqual(h.requests("POST /api/batches/A/seeds"), [{ seed_overrides: { 1: false } }]);
  assert.equal(h.requests(reviewPost)[0].reviews[2].revised_text, "更新第二句");
  assert.deepEqual(h.requests(endpoint), []);
  save.reject(new Error("写入失败"));
  await pending;
  assert.deepEqual(h.requests(endpoint), []);
  h.routes.set(reviewPost, () => ({}));
  await h.exportSelectedSeeds();
  assert.equal(h.requests(reviewPost).length, 2);
  assert.deepEqual(h.requests(endpoint), [
    { speaker_label: "Alice", speaker_name: "Alice", ordinals: [2, 3] },
  ]);
});

await check("P2-40/28 刷新保留未提交的 ASR 和 LLM 表单，采样率提示随设置更新", async () => {
  const h = harness();
  initSettingsView(h.root, h.ctx);
  assert.match(h.root.innerHTML, /id="set-sr-48k-hint"[^>]*>[^<]*44\.1\s*kHz[^<]*48000[^<]*重采样/i);
  const hint = h.$("set-sr-48k-hint");
  assert.ok(hint.classList.contains("is-hidden"));
  const fields = ["asr-model-path", "asr-api-base-url", "asr-api-model", "llm-base-url", "llm-model"];
  for (const key of fields) {
    const input = h.$("set-" + key);
    input.value = "草稿-" + key;
    await input.fire("input");
  }
  document.activeElement = null;
  Object.assign(h.ctx.store.settings, { export_sample_rate: 48000, llm_model: "server" });
  h.ctx.bus.emit("bootstrap:updated", h.ctx.store.bootstrap);
  assert.equal(h.$("set-sr").value, "48000");
  assert.equal(hint.classList.contains("is-hidden"), false);
  for (const key of fields) assert.equal(h.$("set-" + key).value, "草稿-" + key);
});

await check("P2-6/28 合批不显示无效恢复项，提取界面说明 48kHz 仅重采样", async () => {
  const h = review();
  await h.openCorpusMergeModal();
  const html = h.ctx.modal.options.bodyHtml;
  assert.match(html, /id=["']cm-batch-list["']/);
  assert.doesNotMatch(html, /id=["']cm-restore-hf["']/);
  const extract = harness();
  initExtractView(extract.root, extract.ctx);
  assert.match(extract.root.innerHTML, /id="ext-sr-48k-hint"[^>]*>[^<]*44\.1\s*kHz[^<]*48000[^<]*重采样/i);
  const hint = extract.$("ext-sr-48k-hint");
  assert.ok(hint.classList.contains("is-hidden"));
  const sampleRate = extract.$("opt-sr");
  sampleRate.value = "48000";
  await sampleRate.fire("change");
  assert.equal(hint.classList.contains("is-hidden"), false);
});

console.log("前端回归检查通过，共 " + passed + " 项");
