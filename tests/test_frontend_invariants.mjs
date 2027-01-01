// 只需 Node 标准库。用真实 ESM、事件监听器和可控的网络完成顺序驱动各视图。
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const web = new URL("../launcher/web/", import.meta.url);
const webRoot = fileURLToPath(web);
function* webScripts(dir = "") {
  for (const entry of readdirSync(join(webRoot, dir), { withFileTypes: true })) {
    const file = dir + entry.name;
    if (entry.isDirectory()) yield* webScripts(file + "/");
    else if (entry.isFile() && file.endsWith(".js")) yield file;
  }
}

const sources = new Map();
for (const file of [...webScripts()].sort()) {
  const source = readFileSync(join(webRoot, file), "utf8");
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
    if (selector === "#rev-vlist-spacer input.seg-inline-edit") {
      return this.getElementById("rev-vlist-spacer").querySelector("input.seg-inline-edit");
    }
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
  createElement(tag) {
    if (tag !== "template") return new Control(tag);
    return {
      content: new ReviewMarkup("#document-fragment"),
      set innerHTML(html) { this.content.innerHTML = html; },
    };
  }
  appendChild(child) { return this.insertBefore(child, null); }
  append(...nodes) { for (const node of nodes) this.appendChild(node); }
  insertBefore(child, before) {
    // 虚拟列表保留编辑行，只把模板片段中的相邻行移入列表。
    const nodes = child.tagName === "#DOCUMENT-FRAGMENT" ? child.children.splice(0) : [child];
    const index = before ? this.children.indexOf(before) : this.children.length;
    this.children.splice(index, 0, ...nodes);
    for (const node of nodes) node.parentElement = this;
    return child;
  }
  remove() {
    const list = this.parentElement?.children;
    if (list?.includes(this)) list.splice(list.indexOf(this), 1);
  }
  contains(node) { return node === this || this.children.includes(node); }
  closest(selector) {
    if (this.id && selector === "#" + this.id) return this;
    if (selector === "[data-spk]" && this.dataset.spk != null) return this;
    return null;
  }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  get src() { return this.getAttribute("src") ?? ""; }
  set src(value) { this.setAttribute("src", value); }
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

// 布局和虚拟行必须查询渲染出来的节点，不能由 Control 为已删除的控件补建占位符。
function decodeHtml(text) {
  const entities = { amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'" };
  return text.replace(/&(amp|lt|gt|quot|#39);/g, (_, key) => entities[key]);
}

class ReviewMarkup extends Control {
  set value(text) { this._value = this.tagName === "INPUT" ? String(text).replace(/[\r\n]/g, "") : text; }
  get value() { return this._value; }
  set className(value) { this.classList = new Classes(value.split(/\s+/).filter(Boolean)); }
  get className() { return [...this.classList].join(" "); }
  set innerHTML(html) {
    for (let el = document.activeElement; el; el = el.parentElement) {
      if (el === this) document.activeElement.blur();
    }
    this.children.length = 0;
    this.textContent = "";
    this.html = html;
    if (!html) return;
    const stack = [this];
    for (const [token, close, tag, attrs] of html.matchAll(/<!--[\s\S]*?-->|<(\/?)([\w-]+)((?:[^>"]|"[^"]*")*)>|[^<]+/g)) {
      if (token.startsWith("<!--")) continue;
      if (close) {
        stack.pop();
      } else if (tag) {
        const child = stack.at(-1).appendChild(new ReviewMarkup(tag));
        for (const [, name, value] of attrs.matchAll(/([\w-]+)="([^"]*)"/g)) {
          child.setAttribute(name, decodeHtml(value));
        }
        child.id = child.getAttribute("id");
        child.className = child.getAttribute("class") || "";
        for (const [name, value] of child.attributes) {
          if (name.startsWith("data-")) child.dataset[name.slice(5).replace(/-(\w)/g, (_, c) => c.toUpperCase())] = value;
        }
        if (!token.endsWith("/>") && !/^(input|br|hr|img|source|wbr)$/.test(tag)) stack.push(child);
      } else {
        const text = decodeHtml(token);
        for (const el of stack) el.textContent += text;
      }
    }
  }
  get innerHTML() { return this.html; }
  insertAdjacentHTML(position, html) {
    assert.equal(position, "beforeend");
    const template = document.createElement("template");
    template.innerHTML = html;
    this.appendChild(template.content);
  }
  matches(selector) {
    if (selector.startsWith("#")) return this.id === selector.slice(1);
    const attrOnly = /^\[data-([\w-]+)(?:="([^"]*)")?\]$/.exec(selector);
    if (attrOnly) {
      const key = attrOnly[1].replace(/-(\w)/g, (_, c) => c.toUpperCase());
      return this.dataset[key] != null && (attrOnly[2] == null || this.dataset[key] === attrOnly[2]);
    }
    const multiClass = /^(\w*)((?:\.[\w-]+)+)(?:\[data-([\w-]+)(?:="([^"]*)")?\])?$/.exec(selector);
    if (!multiClass) return false;
    const [, tag, classesRaw, dataAttr, dataVal] = multiClass;
    if (tag && tag.toUpperCase() !== this.tagName) return false;
    for (const cls of classesRaw.split(".").filter(Boolean)) {
      if (!this.classList.contains(cls)) return false;
    }
    if (dataAttr) {
      const key = dataAttr.replace(/-(\w)/g, (_, c) => c.toUpperCase());
      return this.dataset[key] != null && (dataVal == null || this.dataset[key] === dataVal);
    }
    return true;
  }
  closest(selector) {
    for (let el = this; el; el = el.parentElement) if (el.matches(selector)) return el;
    return null;
  }
  querySelector(selector) {
    for (const child of this.children) {
      const found = child.matches(selector) ? child : child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
  querySelectorAll(selector) {
    const matches = [];
    for (const child of this.children) {
      if (child.matches(selector)) matches.push(child);
      matches.push(...child.querySelectorAll(selector));
    }
    return matches;
  }
  select() { this.selectionStart = 0; this.selectionEnd = this.value.length; }
}

const unexpected = [];
function unexpectedRequest(path) {
  unexpected.push(path);
  throw new Error("意外请求 " + path);
}
globalThis.fetch = async (path) => unexpectedRequest(path);
globalThis.Audio = Control;
globalThis.CustomEvent ??= class extends Event {
  constructor(type, options) { super(type); this.detail = options.detail; }
};
globalThis.document = Object.assign(new Control(), {
  activeElement: null, documentElement: new Control(), body: new Control(),
});
let timer = 0;
globalThis.window = Object.assign(new Control(), {
  location: { search: "" }, devicePixelRatio: 1,
  dispatchEvent(event) {
    for (const listener of this.listeners.get(event.type) || []) listener(event);
    return !event.defaultPrevented;
  },
  // 不靠真实计时器等待自动保存。测试由用户操作触发真实的 flushPendingSave。
  setTimeout: () => ++timer, clearTimeout() {},
  setInterval: () => ++timer, clearInterval() {},
  requestAnimationFrame: () => ++timer, cancelAnimationFrame() {},
});

// 先跳过注释并把字面量作为整体读取，避免把文案、正则或模板正文里的 import 当成依赖。
// 模板的 ${...} 内仍是 JS 表达式，可能包含真正的动态 import。
function* moduleTokens(source) {
  const token = /\/\/[^\r\n\u2028\u2029]*|\/\*[\s\S]*?\*\/|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|[$\p{ID_Continue}]+|\+\+|--|\S/gu;
  const regexp = /\/(?:\\.|\[(?:\\.|[^\]\\\r\n])*\]|[^/\\[\r\n])+\/[a-z]*/y;
  const template = /(?:\\[\s\S]|[^`\\$]|\$(?!\{))*(?:`|\$\{)/y;
  const interpolations = [];
  let depth = 0, canStartRegexp = true;
  for (let match; (match = token.exec(source));) {
    const { index } = match;
    let [text] = match;
    if (text.startsWith("//") || text.startsWith("/*")) continue;
    if (text === "/" && canStartRegexp) {
      regexp.lastIndex = index;
      if (regexp.test(source)) {
        token.lastIndex = regexp.lastIndex;
        text = "/regexp/";
      }
    } else if (text === "`" || (text === "}" && interpolations.at(-1) === depth)) {
      if (text === "}") interpolations.pop();
      template.lastIndex = token.lastIndex;
      const [chunk] = template.exec(source);
      token.lastIndex = template.lastIndex;
      text = chunk.endsWith("${") ? "${" : "`";
      if (text === "${") interpolations.push(depth);
    } else if (text === "{") depth++;
    else if (text === "}") depth--;
    canStartRegexp = /^(?:[({[=,:;!&|?+*%~^<>/-]|\$\{|return|throw|case|typeof|void|delete|yield|await|in|of|instanceof)$/.test(text);
    yield { text, index };
  }
}

const relativeSpecifier = /^["']\.\.?\//;
function moduleKey(file, spec) {
  return decodeURIComponent(new URL(spec, "https://ve.local/" + file).pathname.slice(1));
}

function rewriteImports(file, source, importEdits) {
  const tokens = [...moduleTokens(source)];
  let result = "", end = 0;
  for (const [i, { text, index }] of tokens.entries()) {
    if (!relativeSpecifier.test(text)) continue;
    const prev = tokens[i - 1]?.text, before = tokens[i - 2]?.text, third = tokens[i - 3]?.text;
    const from = prev === "from" && (before === "}" || before === "*" || third === "import" || third === "as");
    const sideEffect = prev === "import" && before !== ".";
    // 只重写完整的字面量参数，跳过 obj.import(...) 和 import("./" + name)。
    const dynamic = prev === "(" && before === "import" && third !== "." && [")", ","].includes(tokens[i + 1]?.text);
    if (!from && !sideEffect && !dynamic) continue;
    const dependency = moduleKey(file, text.slice(1, -1));
    const edit = importEdits.get(dependency);
    if (edit) edit.count++;
    result += source.slice(end, index) + JSON.stringify(moduleUrl(dependency));
    end = index + text.length;
  }
  for (const { anchor, count } of importEdits.values()) {
    assert.equal(count, 1, file + " 中需要唯一的模块引用 " + anchor);
  }
  return result + source.slice(end);
}

// 所有入口和子模块必须复用同一个 URL，否则 WaveformDeck 的原型补丁只对部分视图生效。
const resolvedModuleUrls = new Map();
const resolvingModules = new Set();
function cacheModuleUrl(file, url) {
  if (resolvedModuleUrls.has(file) && resolvedModuleUrls.get(file) !== url) {
    throw new Error("同一前端模块有不同的加载地址，请先注册带接入点的入口：" + file);
  }
  resolvedModuleUrls.set(file, url);
  return url;
}

// 在内存中重定向相对 import，给控制器增加私有状态和操作的测试入口。
// 除应用自启动外，保留原始模块的全部逻辑。接口移动时明确指出失效的接入点。
function moduleUrl(file, edits = []) {
  if (!edits.length && resolvedModuleUrls.has(file)) return resolvedModuleUrls.get(file);
  if (resolvingModules.has(file)) {
    throw new Error("前端模块循环依赖：" + [...resolvingModules, file].join(" -> "));
  }
  let source = sources.get(file);
  assert.ok(source, "缺少 launcher/web/" + file);
  const importEdits = new Map();
  for (const [anchor, replacement] of edits) {
    // 旧入口显式传入的模块 URL 也只替换真正的模块引用。
    if (relativeSpecifier.test(anchor)) {
      const dependency = moduleKey(file, anchor.slice(1, -1));
      assert.ok(!importEdits.has(dependency), file + " 中重复指定模块接入点 " + anchor);
      importEdits.set(dependency, { anchor, count: 0 });
      cacheModuleUrl(dependency, JSON.parse(replacement));
      continue;
    }
    assert.equal(source.split(anchor).length, 2, file + " 中需要唯一的接入点 " + anchor);
    source = source.replace(anchor, () => replacement);
  }
  resolvingModules.add(file);
  try {
    source = rewriteImports(file, source, importEdits);
    const url = "data:text/javascript;base64," +
      Buffer.from(source + "\n//# sourceURL=launcher/web/" + file + "\n").toString("base64");
    return cacheModuleUrl(file, url);
  } finally {
    resolvingModules.delete(file);
  }
}
const waveUrl = moduleUrl("waveform.js");
const { WaveformDeck, computeKeepSegments } = await import(waveUrl);
const renderWaveform = WaveformDeck.prototype.render;
// 只隔离像素绘制和尺寸观测，保留音频加载、拖动、事件捕获和切句逻辑。
Object.assign(WaveformDeck.prototype, {
  render() {}, _refreshColors() {}, _bindResize() {}, syncSize() { return true; },
});
const reviewUrl = moduleUrl("review.js", [
  ['"./waveform.js"', JSON.stringify(waveUrl)],
  ["    saveReview: () => {",
    "    state, deck, stt, sync, deckView, actions, list, ops, seed, loadBatchDetail, _applyBatchDetail, _renderVirtualRows, selectSegment, stepSegment, applyDecision, undoLast,\n" +
    "    splitCurrentSegment, _selectedSegmentsCrossSpeakers, triggerBatchStt, setCurrentSeed, flushSeedSaves, exportSelectedSeeds,\n" +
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
const { initSettingsView, openRuntimeSwitchModal, openUpdaterModal, renderSetupGate } = await import(settingsUrl);

function modalHost() {
  return {
    isOpen() { return Boolean(this.handle); },
    locks: [],
    open(options) {
      const body = new Control();
      body.innerHTML = options.bodyHtml || "";
      // 按弹窗实际渲染的精度预填区间，不能直接把原始波形坐标塞回输入框。
      const intervals = body.innerHTML.match(/<input\b[^>]*\bid="pm-intervals"[^>]*\bvalue="([^"]*)"/i);
      if (intervals) {
        const field = body.querySelector("#pm-intervals");
        field.tagName = "INPUT";
        field.value = field.defaultValue = decodeHtml(intervals[1]);
      }
      // 浏览器在 onMount 读取初值前就已把预填稿放进输入框。
      const area = body.innerHTML.match(/<textarea\b[^>]*\bid="pm-text"[^>]*>([\s\S]*?)<\/textarea>/i);
      const prefill = area || body.innerHTML.match(/<input\b[^>]*\bid="pm-text"[^>]*\bvalue="([^"]*)"/i);
      if (prefill) {
        const field = body.querySelector("#pm-text");
        field.tagName = area ? "TEXTAREA" : "INPUT";
        const text = decodeHtml(prefill[1]);
        field.defaultValue = area ? text.replace(/\r\n?/g, "\n") : text.replace(/[\r\n]/g, "");
        field.value = field.defaultValue;
      }
      this.options = options;
      const handle = {
        body, footer: new Control(),
        close: () => {
          if (this.handle !== handle) return;
          if (document.activeElement?.parentElement === body) document.activeElement.blur();
          this.handle = null;
          options.onClose?.();
        },
        setLocked: (value) => this.locks.push(value),
      };
      this.handle = handle;
      options.onMount?.(handle);
      return handle;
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
    calls.push({ key, path, body });
    if (!routes.has(key)) return unexpectedRequest(key);
    return routes.get(key)(body, path);
  }
  const ctx = {
    ...app._ctx,
    prefetchMedia: () => Promise.resolve(false),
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
  const spacer = new ReviewMarkup();
  h.root.nodes.set("#rev-vlist-spacer", spacer);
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
  view._renderVirtualRows();
  const viewport = h.$("rev-vlist-viewport");
  const row = (index = view.state.currentSegIndex) => {
    const element = spacer.querySelector('.vlist-row[data-seg-idx="' + index + '"]');
    assert.ok(element, "未渲染片段行 " + index);
    return element;
  };
  const preview = () => row().querySelector(".seg-text-preview").textContent;
  const beginEdit = async () => {
    await viewport.fire("dblclick", { target: row() });
    return spacer.querySelector("input.seg-inline-edit");
  };
  const typeText = async (input, text) => {
    input.value = text;
    await viewport.fire("input", { target: input });
  };
  const edit = async (text) => {
    const input = await beginEdit();
    assert.ok(input, "双击后未进入行内编辑");
    await typeText(input, text);
    await viewport.fire("keydown", { target: input, key: "Enter" });
  };
  return { ...h, ...view, row, preview, viewport, beginEdit, typeText, edit };
}

function reviewWithShortcuts() {
  // 只触发本视图的快捷键，避免此前创建的工作台同时撤销。
  const previous = new Set(window.listeners.get("keydown"));
  const h = review();
  const keydown = [...window.listeners.get("keydown")].find((fn) => !previous.has(fn));
  return { ...h, keydown };
}

async function partialIntervalSubmit(h, intervals) {
  await h.applyDecision("partial");
  const { handle, options } = h.ctx.modal;
  handle.body.querySelector("#pm-intervals").value = intervals;
  const apply = options.footerButtons.at(-1);
  return () => apply.onClick(handle);
}

function segmentedPartialReview() {
  const parts = [{ start: 0, end: 1, text: "前段 & 引语" }, { start: 2, end: 3, text: "后段 <保留>" }];
  return {
    ordinal: 1, filename: "1.wav", label: "partial", partial_intervals: [[1, 2]],
    partial_text: parts.map((part) => part.text).join("\n"), partial_texts: parts,
  };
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
  assert.equal(h.$("exp-save-review-btn").disabled, locked);
  assert.equal(h.deck._interactionLocked, locked);
}

await check("极简试听布局只保留顶栏识别与撤销，语种和保存状态分别归入标题与波形提示栏", async () => {
  const h = review();
  const layout = new ReviewMarkup();
  layout.innerHTML = h.root.innerHTML;
  for (const selector of [".transcript-box", "#rev-transcript", "#rev-text-label", "#rev-partial-full-hint",
    "#tp-mark-mode", "#tp-span-mode", "#tp-split-seg"]) {
    assert.equal(layout.querySelector(selector), null, selector);
  }
  const stt = layout.querySelector("#rev-run-stt-btn");
  assert.ok(stt.closest(".review-toolbar-right"));
  assert.equal(stt.textContent.trim(), "识别字幕");
  const undo = layout.querySelector("#rev-undo-btn");
  assert.equal(undo.querySelector(".kbd"), null);
  assert.doesNotMatch(undo.textContent, /Ctrl\+Z/i);
  assert.ok(layout.querySelector("#rev-lang-pill").closest(".deck-title-group"));
  assert.ok(layout.querySelector("#rev-save-status").closest(".waveform-hintbar-right"));
});

await check("双击仅替换台词预览，编辑时屏蔽审听热键，Enter 自动保存，Escape 取消，Ctrl+Z 撤销", async () => {
  const h = reviewWithShortcuts();
  const original = { ordinal: 1, filename: "1.wav", label: "correct" };
  h._applyBatchDetail({ ...h.state.detail, reviews: { 1: original } }, { keepSpeaker: true, keepOrdinal: 1 });
  const row = h.row();
  const top = () => row.querySelector(".vlist-row-top").textContent.trim();
  const badge = () => row.querySelector(".vlist-row-bottom").querySelector(".dec-badge").textContent;
  const header = top(), decision = badge();
  assert.match(header, /#001[\s\S]*Alice[\s\S]*3\.00s/);
  assert.ok(decision);
  assert.equal(h.preview(), "台词1");
  const input = await h.beginEdit();
  assert.equal(h.row(), row);
  assert.equal(row.querySelector(".seg-text-preview"), null);
  assert.equal(row.querySelector(".vlist-row-bottom").querySelector("input.seg-inline-edit"), input);
  assert.equal(document.activeElement, input);
  assert.equal(input.value, "台词1");
  assert.deepEqual([top(), badge()], [header, decision]);
  await h.typeText(input, "校对 <A> & B");
  for (const key of ["2", " ", "ArrowDown"]) {
    h.keydown({ key, target: input, preventDefault: () => assert.fail("编辑中触发了审听热键 " + key) });
  }
  assert.equal(h.state.currentSegIndex, 0);
  assert.deepEqual(h.state.reviews[1], original);
  assert.deepEqual(h.requests(reviewPost), []);
  const { result, timers } = captureTimers(() => h.viewport.fire("keydown", { target: input, key: "Enter" }));
  await result;
  assert.equal(row.querySelector(".seg-inline-edit"), null);
  assert.equal(h.preview(), "校对 <A> & B");
  const autoSave = timers.get(h.state.saveTimer);
  assert.ok(autoSave, "Enter 未安排自动保存");
  autoSave.fn();
  await tick();
  const [saved] = h.requests(reviewPost);
  assert.deepEqual(saved.manual_text_ordinals, [1]);
  assert.deepEqual(saved.reviews[1], { ...original, audio_rel: "1.wav", revised_text: "校对 <A> & B" });

  const next = await h.beginEdit();
  assert.equal(next.value, "校对 <A> & B");
  await h.typeText(next, "应丢弃");
  h.keydown({ key: "z", ctrlKey: true, target: next, preventDefault: () => assert.fail("抢占输入框撤销") });
  await h.viewport.fire("keydown", { target: next, key: "Escape" });
  assert.equal(h.preview(), "校对 <A> & B");
  assert.equal(h.state.saveTimer, null);
  assert.equal(h.requests(reviewPost).length, 1);
  h.keydown({ key: "z", ctrlKey: true, preventDefault() {} });
  await tick();
  assert.equal(h.preview(), "台词1");
  assert.deepEqual(h.requests(reviewPost)[1].reviews[1], original);
});

await check("双击多行保留段台词后直接失焦，原始换行和逐段时间均不变，也不触发保存", async () => {
  const h = review();
  h._applyBatchDetail({ ...h.state.detail, reviews: { 1: segmentedPartialReview() } },
    { keepSpeaker: true, keepOrdinal: 1 });
  const original = segmentedPartialReview();
  const input = await h.beginEdit();
  assert.equal(input.value, "前段 & 引语 ;; 后段 <保留>");
  input.blur();
  await h.viewport.fire("focusout", { target: input });
  assert.equal(h.row().querySelector(".seg-inline-edit"), null);
  assert.equal(h.preview(), original.partial_text);
  assert.deepEqual(h.state.reviews[1], original);
  assert.equal(h.state.undoStack.length, 0);
  assert.equal(h.state.saveTimer, null);
  await h.flushBeforeClose();
  assert.deepEqual(h.requests(reviewPost), []);
});

await check("P1-11/12 保存失败留在原批次，重试切批期间冻结编辑", async () => {
  const h = review();
  const select = h.$("rev-batch-sel");
  const speaker = h.$("exp-speaker"), lang = h.$("exp-lang");
  speaker.value = "Alice 导出名";
  lang.value = "JA";
  await speaker.fire("input");
  await lang.fire("change");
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
  assert.deepEqual([speaker.value, lang.value], ["Alice 导出名", "JA"]);
  assert.deepEqual(h.requests("GET /api/batches/B"), []);
  assert.equal(h.state.reviews[1].revised_text, "必须保留的人工稿");
  assert.ok(h.sync.hasManualText(1));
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
  assert.equal(await h.beginEdit(), null);
  await h.applyDecision("wrong");
  h.stepSegment(1);
  assert.equal(h.state.currentSegIndex, 0);
  assert.equal(h.state.reviews[1].revised_text, "必须保留的人工稿");
  assert.equal(h.state.reviews[1].label, undefined);
  detail.resolve({
    name: "B", default_speaker_name: "单人声线", languages: [], speakers: [],
    segments: [{ ...h.state.detail.segments[0], path: "B/1.wav", speaker_label: "" }],
    reviews: {}, manifest: {}, seed_overrides: {},
  });
  assert.equal(await retry, true, JSON.stringify(h.messages));
  assert.equal(h.state.currentBatch, "B");
  assert.equal(select.value, "B");
  assert.deepEqual([speaker.value, lang.value], ["单人声线", "auto"]);
  assert.equal(h.$("exp-only-spk").checked, false);
  assert.equal(h.state.batchSwitching, false);
  assertLocked(h, false);
});

await check("S5-1 导入切批关闭部分混入弹窗，旧回调无法覆盖同序号同名音频", async () => {
  const h = review();
  const submit = await partialIntervalSubmit(h, "0-0.5");
  assert.equal(h.ctx.modal.isOpen(), true);
  const saved = { ordinal: 1, filename: "1.wav", label: "correct", revised_text: "新批次校对稿" };
  h.routes.set("POST /api/media/expand-paths", () => ({ items: [{ is_dir: true, input: "B" }] }));
  h.routes.set("POST /api/batches/import-folder", () => ({ name: "B", batches: [{ name: "B", accepted_count: 1 }] }));
  h.routes.set("GET /api/batches/B", () => ({
    name: "B", speakers: [], reviews: { 1: { ...saved } }, manifest: {}, seed_overrides: {},
    segments: [{ ...h.state.detail.segments[0], path: "B/1.wav", speaker_label: "" }],
  }));
  await h.handleNativeDrop(["B"]);
  assert.equal(h.state.currentBatch, "B");
  assert.equal(h.ctx.modal.isOpen(), false);
  await submit();
  assert.ok(h.messages.some((m) => m.level === "warn" && m.message.includes("取消旧弹窗提交")));
  assert.deepEqual(h.state.reviews[1], saved);
  h.onDeactivate();
  await tick();
  assert.deepEqual(h.requests("POST /api/batches/B/review"), []);
});

const sttKey = (batch, relative, ordinal) => [batch, relative, ordinal].join("\0");

function assertRunningEditStt(h, key, manual, editSig) {
  const entry = h.stt.getEntry(key);
  assert.equal(entry?.phase, "running");
  assert.equal(entry.editSig, editSig);
  assert.equal(entry.manual, manual);
}

function boundarySttForFirstSegment(h) {
  h.state.reviews[1] = { ordinal: 1, filename: "1.wav", boundary_adjust: { left_delta: 0.1, right_delta: 0 } };
  return {
    status: "done", batch: "A", ordinal: 1, audio_file: "1.wav", target_field: "revised_text",
    edit_sig: JSON.stringify([false, 0.1, 0, []]), text: "迟到的识别稿",
  };
}

await check("P1-R4 首次写入失败，排队保存仍将手工稿标为人工修改", async () => {
  const h = review();
  const first = deferred();
  const save = h.$("exp-save-review-btn");
  const stt = boundarySttForFirstSegment(h);
  await h.edit("手工台词");
  h.routes.set(reviewPost, () => first.promise);
  const writing = save.fire("click");
  await tick();
  assert.deepEqual(h.requests(reviewPost)[0].manual_text_ordinals, [1]);
  h.routes.set(reviewPost, () => ({}));
  const queued = save.fire("click");
  await tick();
  assert.equal(h.requests(reviewPost).length, 1);
  h.ctx.bus.emit("segment_stt", stt);
  first.reject(new Error("首次写入失败"));
  await Promise.all([writing, queued]);
  const posts = h.requests(reviewPost);
  assert.equal(posts.length, 2);
  assert.deepEqual(posts[1].manual_text_ordinals, [1]);
  assert.equal(posts[1].reviews[1].revised_text, "手工台词");
  assert.equal(h.state.reviews[1].revised_text, "手工台词");
  assert.equal(h.sync.manualTextCount, 0);
});

await check("标注版本冲突后拉新并重试，同时保留人工稿和另一句的服务端纠偏", async () => {
  const h = review();
  const url = "/api/batches/A/review";
  const second = { ordinal: 2, filename: "2.wav", revised_text: "旧稿" };
  h._applyBatchDetail({ ...h.state.detail, review_revision: 7, reviews: { 2: second } },
    { keepSpeaker: true, keepOrdinal: 1 });
  await h.edit("第一句手工稿");
  // 服务端已把第一句改归他人。合并仍保留本地稿，当前人物的预览应切到第二句。
  const [first, next, last] = h.state.detail.segments;
  const current = { ...next, path: "A/Alice/2.wav", relative: "Alice/2.wav",
    has_video_source: true, video_is_clip: true, video_path: "A/Alice/2.mp4" };
  h.routes.set("GET /api/waveform", () => ({ ...peaks(), peaks: [.25, .75] }));
  const latest = {
    ...h.state.detail, review_revision: 8,
    segments: [{ ...first, speaker_label: "Empty" }, current, last],
    reviews: { 1: { ordinal: 1, filename: "1.wav", revised_text: "服务端原稿" },
      2: { ...second, revised_text: "第二句 LLM 纠偏稿" } },
  };
  h.routes.set("GET /api/batches/A", () => latest);
  // 让真实请求封装解析 HTTP 状态和错误码。
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (path, init) => {
      if (path !== url || init.method !== "POST") return unexpectedRequest(path);
      const stale = JSON.parse(init.body).base_revision !== latest.review_revision;
      return stale
        ? { ok: false, status: 409, json: async () => ({ code: "review_conflict", review_revision: 8 }) }
        : { ok: true, status: 200, json: async () => ({ ok: true, data: { review_revision: 9 } }) };
    };
    h.routes.set(reviewPost, (body) => app.api.post(url, body));
    assert.deepEqual(await h.$("exp-save-review-btn").fire("click"), [true]);
  } finally {
    globalThis.fetch = originalFetch;
  }
  const posts = h.requests(reviewPost);
  assert.deepEqual(posts.map((p) => p.base_revision), [7, 8]);
  assert.equal(h.requests("GET /api/batches/A").length, 1);
  assert.equal(posts[0].reviews[2].revised_text, "旧稿");
  assert.equal(posts[1].reviews[1].revised_text, "第一句手工稿");
  assert.deepEqual(posts[1].manual_text_ordinals, [1]);
  assert.deepEqual(posts[1].reviews[2], latest.reviews[2]);
  assert.deepEqual(h.state.detail.reviews, posts[1].reviews);
  assert.equal(h.state.reviewRevision, 9);
  assert.equal(h.sync.dirtyOrdCount, 0);
  assert.equal(h.state.currentSegIndex, 1);
  assert.equal(h.$("deck-filename").textContent, current.filename);
  assert.equal(h.deck.audio.src, app.mediaUrl(current.path));
  assert.equal(h.deck.path, current.path);
  assert.deepEqual(h.deck.peaks, [.25, .75]);
  assert.equal(h.$("deck-video-player").src, app.mediaUrl(current.video_path));
});

await check("P1-2 保存失败后切到第二句，迟到的 STT 和缓存回放均保留第一句人工稿", async () => {
  const h = review();
  const { state } = h;
  const stt = boundarySttForFirstSegment(h);
  h.routes.set(reviewPost, () => { throw new Error("写入失败"); });
  await h.edit("第一句人工稿");
  h.selectSegment(1, false);
  await tick();
  assert.deepEqual(h.requests(reviewPost)[0].manual_text_ordinals, [1]);
  assert.ok(h.messages.some((m) => m.level === "error" && m.message.includes("写入失败")));
  await h.edit("第二句草稿");
  assert.equal(state.transcriptDraftOrd, 2);
  assert.ok(h.sync.hasManualText(1));
  h.ctx.bus.emit("segment_stt", stt);
  assert.equal(state.reviews[1].revised_text, "第一句人工稿");
  const key = sttKey(stt.batch, stt.audio_file, stt.ordinal);
  const cached = h.stt.getCachedEvent(key);
  assert.equal(cached.blockedManual, true);

  // 未带拦截标记的旧缓存也要按句检查未确认的人工稿，不能只保护当前编辑框。
  h.stt.setCachedEvent(key, { ...cached, blockedManual: false });
  h._applyBatchDetail({ ...state.detail, reviews: state.reviews }, { keepSpeaker: true, keepOrdinal: 2 });
  assert.equal(h.stt.hasCachedEvent(key), false);
  assert.equal(state.reviews[1].revised_text, "第一句人工稿");
  assert.ok(h.sync.hasManualText(1));
});

await check("S4-P1-03/S4-2 跨人物或混选未归属散句禁用合并，直接触发也不提交", async () => {
  for (const [label, reason] of [["Bob", "跨不同人物"], ["_minor_speakers", "未归属散句"], ["", "未归属散句"]]) {
    const h = review();
    h.state.activeSpeaker = "";
    h.state.selectedSegIndices = new Set([0, 1]);
    h.state.detail.segments[1].speaker_label = label;
    h.ctx.bus.emit("settings:change", h.ctx.store.settings);
    const merge = h.$("rev-merge-segs-btn");
    assert.equal(h._selectedSegmentsCrossSpeakers(), true);
    assert.equal(merge.disabled, true);
    await merge.fire("click");
    assert.ok(h.messages.some((m) => m.level === "warn" && m.message.includes(reason)));
    assert.deepEqual(h.requests("POST /api/batches/A/segments/merge"), []);
  }
});

await check("P1-R5/P1-4 未完成批次锁定结构编辑，待重整时只允许试听", async () => {
  const h = review();
  Object.assign(h.deck, { duration: 3, _playheadSec: 1, spanSelect: [0.5, 1] });
  h.state.selectedSegIndices = new Set([0, 1]);
  h.state.undoStack.push({ kind: "batch_edit", label: "切分片段" });
  const buttons = ["rev-merge-segs-btn", "btn-span-excise", "btn-span-create",
    "spk-rename-btn", "spk-merge-btn", "rev-undo-btn"];
  for (const completed of [true, false]) {
    h.state.detail.batch_completed = completed;
    h.ctx.bus.emit("settings:change", h.ctx.store.settings);
    for (const id of buttons) assert.equal(h.$(id).disabled, !completed, id);
    assert.equal(h.$("rev-incomplete-pill").classList.contains("is-hidden"), completed);
    assertLocked(h, false);
  }
  await h.splitCurrentSegment();
  assert.deepEqual(h.requests("POST /api/batches/A/segments/split"), []);
  await h.edit("归档期间可编辑");
  assert.equal(h.$("rev-undo-btn").disabled, false);
  await h.$("exp-save-review-btn").fire("click");
  assert.equal(h.requests(reviewPost)[0].reviews[1].revised_text, "归档期间可编辑");

  h.state.detail.regroup_pending = true;
  h.ctx.bus.emit("settings:change", h.ctx.store.settings);
  const notice = h.$("rev-incomplete-pill");
  assert.equal(notice.classList.contains("is-hidden"), false);
  assert.match(notice.textContent, /重整.*试听/);
  assert.equal(h.$("tp-next").disabled, false);
  for (const id of ["exp-save-review-btn", "rev-run-stt-btn", "spk-seeds-btn", "seed-reset-auto-btn", "seed-run-export-btn"]) {
    assert.equal(h.$(id).disabled, true, id);
  }
  h.state.detail.segments[0].context = {
    available: true, stem_path: "A/stem.wav", core_start: 2, core_end: 5, stem_duration: 8, max_pad: 2,
  };
  h.state.activeContextPad = 1;
  const boundary = { left_delta: -0.5, right_delta: 0.4 };
  h.state.reviews[1].boundary_adjust = { ...boundary };
  const dirtySeq = h.state.reviewDirtySeq;
  const pad = h.$("wave-pad-input");
  pad.value = "0.1";
  await pad.fire("change");
  assert.ok(h.messages.some((m) => m.level === "warn" && /无法缩小窗口/.test(m.message)));
  assert.equal(Number(pad.value), 1);
  assert.equal(h.state.activeContextPad, 1);
  assert.deepEqual(h.state.reviews[1].boundary_adjust, boundary);
  assert.equal(h.state.reviewDirtySeq, dirtySeq);

  assert.equal(await h.beginEdit(), null);
  await h.applyDecision("wrong");
  h.setCurrentSeed(false);
  h.saveReview();
  await tick();
  assert.equal(h.state.reviews[1].revised_text, "归档期间可编辑");
  assert.equal(h.state.reviews[1].label, undefined);
  assert.equal(h.requests(reviewPost).length, 1);
  assert.deepEqual(h.requests("POST /api/batches/A/seeds"), []);
});

await check("同批刷新保留导出设置，按服务端操作 ID 截断撤销栈并拒绝同名异路径的标注撤销", async () => {
  const h = review();
  const { state } = h;
  h._applyBatchDetail({ ...state.detail, structure_undo_ids: ["old", "live"] }, { keepSpeaker: true });
  await h.edit("原音频的修改");
  await h.$("exp-save-review-btn").fire("click");
  h.$("exp-speaker").value = "导出别名";
  h.$("exp-lang").value = "JA";
  h.$("exp-only-spk").checked = false;
  h.$("exp-video-clips").checked = true;
  const segments = state.detail.segments.map((s) => s.ordinal === 1
    ? { ...s, relative: "other/1.wav", path: "A/other/1.wav" } : s);
  const replacement = { ordinal: 1, filename: "1.wav", revised_text: "新音频的台词" };
  h._applyBatchDetail({
    ...state.detail, segments, reviews: { 1: replacement }, languages: ["zh"], batch_has_video: true,
    structure_undo_ids: ["external", "live"],
  }, { keepSpeaker: true, keepOrdinal: 1, preserveUndo: true });
  assert.deepEqual(state.undoStack.map((item) => item.opId || item.kind), ["live", "review"]);
  assert.deepEqual([h.$("exp-speaker").value, h.$("exp-lang").value, h.$("exp-only-spk").checked,
    h.$("exp-video-clips").checked], ["导出别名", "JA", false, true]);
  await h.undoLast();
  assert.deepEqual(state.reviews[1], replacement);
  assert.ok(h.messages.some((m) => m.level === "warn" && m.message.includes("音频已变化")));
  assert.equal(h.requests(reviewPost).length, 1);

  const undo = "POST /api/batches/A/undo-edit";
  h.routes.set(undo, () => {
    throw Object.assign(new Error("撤销记录已变化"), {
      status: 409, payload: { structure_undo_ids: ["external", "live", "new"] },
    });
  });
  await h.undoLast();
  assert.deepEqual(h.requests(undo), [{ op_id: "live" }]);
  assert.deepEqual(state.undoStack, []);
  assert.equal(h.$("rev-undo-btn").disabled, true);
  assert.deepEqual(state.reviews[1], replacement);
});

await check("切批重入后撤销改归，只能选中当前人物的剩余片段，无片段时清空播放源", async () => {
  for (const hasSecond of [true, false]) {
    const h = review();
    const { state } = h;
    const [first, second] = state.detail.segments;
    const bob = { ...second, speaker_label: "Bob" };
    const correct = { ordinal: 1, filename: first.filename, label: "correct" };
    const restored = {
      ...state.detail, speakers: [{ speaker_label: "Alice" }, { speaker_label: "Bob" }],
      segments: hasSecond ? [first, bob] : [first], reviews: { 1: correct }, structure_undo_ids: [],
    };
    // 切回 A 时只有服务端操作 ID，没有改归前的人物和选中序号快照。
    h.routes.set("GET /api/batches/B", () => ({ ...state.detail, name: "B", segments: [], speakers: [] }));
    h.routes.set("GET /api/batches/A", () => ({
      ...restored, structure_undo_ids: ["reassign"],
      segments: restored.segments.map((s) => ({ ...s, speaker_label: "Bob" })),
    }));
    assert.equal(await h.loadBatchDetail("B"), true);
    assert.equal(await h.loadBatchDetail("A"), true);
    const target = new Control("button");
    Object.assign(target.dataset, { spk: "Bob", spkMode: "speaker" });
    await h.$("rev-speaker-capsules").fire("click", { target });
    assert.deepEqual([state.activeSpeaker, state.currentSegIndex, h.deck.path], ["Bob", 0, first.path]);

    const undo = "POST /api/batches/A/undo-edit";
    h.routes.set(undo, () => ({ detail: restored }));
    await h.undoLast();
    assert.deepEqual(h.requests(undo), [{ op_id: "reassign" }]);
    assert.equal(state.activeSpeaker, "Bob");
    assert.deepEqual(state.filteredIndices, hasSecond ? [1] : []);
    assert.equal(state.currentSegIndex, hasSecond ? 1 : -1);
    assert.equal(h.deck.path, hasSecond ? bob.path : "");
    assert.equal(h.deck.audio.src, hasSecond ? app.mediaUrl(bob.path) : "");
    await h.applyDecision("wrong");
    assert.deepEqual(state.reviews[1], correct);
    if (hasSecond) assert.equal(state.reviews[2].label, "wrong");
  }
});

await check("409 合并和重连刷新按序号重映射多选，剔除改归他人的片段和锚点", async () => {
  const h = review();
  const { state } = h;
  const [first, second, third] = state.detail.segments.map((s) => ({ ...s, speaker_label: "Bob" }));
  state.activeSpeaker = "Bob";
  h._applyBatchDetail({
    ...state.detail, speakers: [{ speaker_label: "Alice" }, { speaker_label: "Bob" }],
    segments: [first, third], review_revision: 1,
  }, { keepSpeaker: true, keepOrdinal: 3 });
  state.selectedSegIndices = new Set([0, 1]);
  state.lastAnchorSegIdx = 1;
  await h.edit("第三句校对稿");

  // #1 改归 Alice，#2 恢复可见。原下标 1 仍属 Bob，但锚点应跟随 #3 移到下标 2。
  const moved = { ...first, speaker_label: "Alice" };
  h.routes.set("GET /api/batches/A", () => ({
    ...state.detail, review_revision: 2, segments: [moved, { ...second, stt_pending: true }, third],
  }));
  h.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision === 1) throw Object.assign(new Error("保存冲突"), { status: 409, code: "review_conflict" });
    return { review_revision: 3 };
  });
  assert.deepEqual(await h.$("exp-save-review-btn").fire("click"), [true]);
  assert.deepEqual(h.requests(reviewPost).map((p) => p.base_revision), [1, 2]);
  assert.equal(h.requests(reviewPost)[1].reviews[3].revised_text, "第三句校对稿");
  assert.deepEqual(state.selectedSegIndices, new Set([2]));
  assert.equal(state.lastAnchorSegIdx, 2);

  // 再选上 #2，重连时 #3 也已改归 Alice，仍须保留 #2 并清除锚点。
  state.selectedSegIndices.add(1);
  h.routes.set("GET /api/batches/A", () => ({
    ...state.detail, review_revision: 4, segments: [moved, second, { ...third, speaker_label: "Alice" }],
  }));
  h.ctx.bus.emit("sse:open", { reconnect: true });
  await tick();
  assert.equal(state.activeSpeaker, "Bob");
  assert.deepEqual(state.selectedSegIndices, new Set([1]));
  assert.equal(state.lastAnchorSegIdx, -1);
});

await check("选种中重命名、合并和撤销均同步人物名与实际导出目录", async () => {
  const h = review();
  const { state, ctx } = h;
  const base = state.detail;
  const detail = (name, ids) => ({
    ...base, structure_undo_ids: ids,
    speakers: [...new Set([name, "Bob"])].map((speaker_label) => ({ speaker_label })),
    segments: base.segments.map((seg) => ({ ...seg, speaker_label: seg.ordinal === 3 ? "Bob" : name })),
  });
  const checkName = (name) => {
    assert.deepEqual([state.activeSpeaker, h.$("exp-speaker").value, h.$("seed-exp-name").value],
      [name, name, name]);
  };
  h._applyBatchDetail(detail("Alice", []), { keepSpeaker: true });
  h.$("exp-speaker").value = "Alice";
  await h.$("spk-seeds-btn").fire("click");
  ctx.modal.prompt = async () => "Carol";
  h.routes.set("POST /api/batches/A/speakers/rename", () => ({
    op_id: "rename", renamed_to: "Carol", detail: detail("Carol", ["rename"]),
  }));
  await h.$("spk-rename-btn").fire("click");
  checkName("Carol");

  h.routes.set("POST /api/batches/A/speakers/merge", () => ({
    op_id: "merge", detail: detail("Bob", ["rename", "merge"]),
  }));
  await h.$("spk-merge-btn").fire("click");
  ctx.modal.handle.body.querySelector("#spk-merge-target").value = "Bob";
  await ctx.modal.options.footerButtons.at(-1).onClick(ctx.modal.handle);
  checkName("Bob");
  const endpoint = "POST /api/batches/A/speakers/export-seeds";
  h.routes.set(endpoint, () => ({ count: 3 }));
  await h.exportSelectedSeeds();
  assert.deepEqual(h.requests(endpoint), [{ speaker_label: "Bob", speaker_name: "Bob", ordinals: [1, 2, 3] }]);

  const undo = "POST /api/batches/A/undo-edit";
  h.routes.set(undo, ({ op_id }) => ({ detail: op_id === "merge" ? detail("Carol", ["rename"]) : detail("Alice", []) }));
  await h.undoLast();
  checkName("Carol");
  await h.undoLast();
  checkName("Alice");
  assert.deepEqual(h.requests(undo), [{ op_id: "merge" }, { op_id: "rename" }]);
});

await check("跨人物撤销选种和标注时编辑区仍显示当前人物选中的句子", async () => {
  const h = review();
  const { state } = h;
  h.ctx.store.settings.auto_next_on_rate = false;
  state.detail.speakers[1].speaker_label = "Bob";
  for (const seg of state.detail.segments.slice(1)) seg.speaker_label = "Bob";
  await h.applyDecision("correct");
  await h.$("exp-save-review-btn").fire("click");
  await h.$("spk-seeds-btn").fire("click");
  h.setCurrentSeed(false);
  await h.flushSeedSaves();
  const target = new Control("button");
  Object.assign(target.dataset, { spk: "Bob", spkMode: "speaker" });
  await h.$("rev-speaker-capsules").fire("click", { target });
  h.selectSegment(2, false);
  for (const kind of ["seeds", "review"]) {
    assert.equal(state.undoStack.at(-1).kind, kind);
    await h.undoLast();
    assert.equal(state.activeSpeaker, "Bob");
    assert.deepEqual(state.filteredIndices, [1, 2]);
    assert.equal(state.currentSegIndex, 2);
    assert.equal(h.deck.path, "A/3.wav");
    assert.equal(h.preview(), "台词3");
  }
  await h.flushSeedSaves();
  assert.equal(state.detail.segments[0].is_seed, true);
  assert.equal(state.reviews[1], undefined);
});

await check("撤销标签保留边界自动稿，只有恢复不同的人工台词才上报人工修改", async () => {
  const h = review();
  h.ctx.store.settings.auto_next_on_rate = false;
  const event = boundarySttForFirstSegment(h);
  Object.assign(h.state.reviews[1], {
    revised_text: event.text, boundary_stt_auto: true, stt_edit_sig: event.edit_sig,
  });
  await h.applyDecision("correct");
  await h.$("exp-save-review-btn").fire("click");
  await h.undoLast();
  const restored = h.requests(reviewPost).at(-1);
  assert.deepEqual(restored.manual_text_ordinals, []);
  assert.equal(restored.reviews[1].label, undefined);
  assert.equal(restored.reviews[1].boundary_stt_auto, true);
  assert.equal(restored.reviews[1].revised_text, event.text);

  await h.edit("第一次校对");
  await h.$("exp-save-review-btn").fire("click");
  await h.applyDecision("correct");
  await h.undoLast();
  assert.deepEqual(h.requests(reviewPost).at(-1).manual_text_ordinals, []);
  await h.edit("第二次校对");
  await h.$("exp-save-review-btn").fire("click");
  await h.undoLast();
  const manual = h.requests(reviewPost).at(-1);
  assert.deepEqual(manual.manual_text_ordinals, [1]);
  assert.equal(manual.reviews[1].revised_text, "第一次校对");
  assert.equal(manual.reviews[1].boundary_stt_auto, undefined);
});

await check("导出种子不推进标注版本仅同步选种，撤销首次改词遇到 409 仍保留删除操作", async () => {
  const h = review();
  const original = { ordinal: 1, filename: "1.wav", audio_rel: "1.wav", label: "correct" };
  h._applyBatchDetail({ ...h.state.detail, reviews: { 1: original }, review_revision: 4 },
    { keepSpeaker: true, keepOrdinal: 1 });
  h.routes.set("POST /api/batches/A/speakers/export-seeds", () => ({
    count: 3, seed_revision: 5, review_revision: 5, seed_overrides: { 1: true },
  }));
  await h.exportSelectedSeeds();
  assert.equal(h.state.reviewRevision, 4);
  assert.deepEqual(h.state.seedOverrides, { 1: true });
  assert.deepEqual(h.state.detail.seed_overrides, { 1: true });

  h.routes.set(reviewPost, () => ({ review_revision: 6 }));
  await h.edit("第一次改词");
  await h.$("exp-save-review-btn").fire("click");
  const latest = deferred();
  h.routes.set("GET /api/batches/A", () => latest.promise);
  h.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision === 6) throw Object.assign(new Error("标注版本冲突"), { status: 409, code: "review_conflict" });
    return { review_revision: 8 };
  });
  const undo = h.undoLast();
  await tick();
  assert.equal(h.state.reviews[1].revised_text, undefined);
  assert.equal(h.state.detail.reviews[1].revised_text, "第一次改词");
  const other = { ordinal: 2, filename: "2.wav", revised_text: "后台纠偏" };
  latest.resolve({ ...h.state.detail, review_revision: 7, reviews: {
    1: { ...original, revised_text: "第一次改词" }, 2: other,
  } });
  await undo;
  const posts = h.requests(reviewPost);
  assert.deepEqual(posts.map((p) => p.base_revision), [4, 6, 7]);
  for (const post of posts.slice(1)) {
    assert.deepEqual(post.manual_text_ordinals, [1]);
    assert.deepEqual(post.reviews[1], original);
  }
  assert.deepEqual(h.state.detail.reviews, { 1: original, 2: other });
  assert.deepEqual(h.state.reviews, h.state.detail.reviews);
  assert.equal(h.preview(), "台词1");
  assert.equal(h.state.reviewRevision, 8);
});

await check("一键信任主输出保存失败时保留草稿并提示重试", async () => {
  const h = review();
  h.ctx.modal.confirm = async () => true;
  h.state.detail.segments[0].view = "A";
  h.routes.set(reviewPost, () => { throw new Error("磁盘忙"); });
  await h.$("rev-trust-main-btn").fire("click");
  assert.equal(h.requests(reviewPost)[0].reviews[1].label, "correct");
  assert.equal(h.state.reviews[1].label, "correct");
  assert.ok(h.sync.isOrdDirty(1));
  assert.ok(h.messages.some((m) => m.level === "warn" && m.message.includes("重试保存")));
  assert.ok(!h.messages.some((m) => m.level === "success"));
});

function llmSubmitButton(h) {
  h.openLlmCorrectionModal();
  const modal = h.ctx.modal;
  const start = modal.options.footerButtons.find((button) => button.id === "llm-start-btn");
  const args = { ...modal.handle, button: new Control("button") };
  return () => start.onClick(args);
}

await check("LLM 终态先于提交响应到达，确认任务后重放纠偏结果并解除占用", async () => {
  const h = review();
  const submitted = deferred();
  const endpoint = "POST /api/batches/A/llm-correct";
  h.routes.set(endpoint, () => submitted.promise);
  const submit = llmSubmitButton(h);
  const pending = submit();
  await tick();
  assert.equal(h.requests(endpoint).length, 1);
  h.ctx.bus.emit("llm_correction_progress", {
    batch: "A", job_id: "fast", status: "complete",
    result: { updated_count: 1, review_revision: 3,
      reviews: { 1: { ordinal: 1, filename: "1.wav", revised_text: "快速纠偏稿" } } },
  });
  assert.equal(h.state.reviews[1], undefined);
  assert.equal(h.$("rev-llm-correct-btn").disabled, true);
  submitted.resolve({ started: true, batch: "A", job_id: "fast" });
  await pending;
  assert.equal(h.state.reviews[1].revised_text, "快速纠偏稿");
  assert.equal(h.state.reviewRevision, 3);
  assert.equal(h.$("rev-llm-correct-btn").disabled, false);
  assertLocked(h, false);
});

await check("LLM 纠偏跨批完成只提示原批次，不提示撤销当前批次", async () => {
  const h = review();
  h.routes.set("POST /api/batches/A/llm-correct", () => ({ started: true, batch: "A", job_id: "job-A" }));
  await llmSubmitButton(h)();
  h.routes.set("GET /api/batches/B", () => ({
    ...h.state.detail, name: "B", segments: [{ ...h.state.detail.segments[0], path: "B/1.wav", text: "B 原句" }],
  }));
  assert.equal(await h.loadBatchDetail("B"), true);
  h.ctx.bus.emit("llm_correction_progress", {
    batch: "A", job_id: "job-A", status: "complete",
    result: { updated_count: 1, reviews: { 1: { ordinal: 1, filename: "1.wav", revised_text: "A 纠偏稿" } } },
  });
  const toast = h.messages.at(-1);
  assert.equal(toast.level, "success");
  assert.match(toast.message, /批次.*A.*纠偏/);
  assert.doesNotMatch(toast.message, /Ctrl\+Z/);
  assert.equal(h.state.undoStack.length, 0);
  assert.equal(h.state.reviews[1], undefined);
  assert.equal(h.preview(), "B 原句");
});

await check("S5-v8-4 行内编辑未改字时同步后台 LLM 纠偏，Escape 后保留服务端新词", async () => {
  const h = review();
  const job = { batch: "A", job_id: "clean-inline" };
  h.routes.set("POST /api/batches/A/llm-correct", () => ({ ...job, started: true }));
  await llmSubmitButton(h)();
  h.ctx.modal.handle?.close();
  const input = await h.beginEdit();
  assert.equal(input.value, "台词1");
  const corrected = { ordinal: 1, filename: "1.wav", revised_text: "后台纠偏新词" };
  h.ctx.bus.emit("llm_correction_progress", {
    ...job, status: "complete",
    result: { review_revision: 2, updated_count: 1, reviews: { 1: corrected } },
  });
  assert.deepEqual(h.state.reviews[1], corrected);
  assert.equal(h.row().querySelector("input.seg-inline-edit"), input);
  assert.equal(document.activeElement, input);
  assert.equal(input.value, corrected.revised_text);
  assert.equal(h.state.inlineEditInitialVal, corrected.revised_text);
  await h.viewport.fire("keydown", { target: input, key: "Escape" });
  assert.equal(h.preview(), corrected.revised_text);
  assert.equal(h.state.saveTimer, null);
  assert.deepEqual(h.requests(reviewPost), []);
});

await check("后台 LLM 纠偏、防抖保存和 SSE 重连保留行内草稿，只有 Enter 才提交新词", async () => {
  const h = review();
  const original = { ordinal: 2, filename: "2.wav", audio_rel: "2.wav", label: "correct", revised_text: "已保存台词" };
  h._applyBatchDetail({ ...h.state.detail, reviews: { 2: { ...original } }, review_revision: 1 },
    { keepSpeaker: true, keepOrdinal: 2 });
  h.routes.set("POST /api/batches/A/llm-correct", () => ({ started: true, batch: "A", job_id: "background" }));
  h.routes.set(reviewPost, ({ base_revision }) => ({ review_revision: base_revision + 1 }));
  await llmSubmitButton(h)();
  h.ctx.modal.handle?.close();
  const input = await h.beginEdit();
  const draft = "正在输入的台词";
  await h.typeText(input, draft);
  const assertDraft = () => {
    assert.equal(h.row(1).querySelector("input.seg-inline-edit"), input);
    assert.equal(document.activeElement, input);
    assert.equal(input.value, draft);
    assert.equal(h.state.inlineEditOrd, 2);
    assert.deepEqual(h.state.reviews[2], original);
  };

  const corrected = { ordinal: 1, filename: "1.wav", revised_text: "第一句纠偏" };
  const { timers } = captureTimers(() => h.ctx.bus.emit("llm_correction_progress", {
    batch: "A", job_id: "background", status: "complete",
    result: { review_revision: 2, updated_count: 2,
      reviews: { 1: corrected, 2: { ...original, revised_text: "第二句纠偏" } } },
  }));
  assertDraft();
  assert.equal(h.row(0).querySelector(".seg-text-preview").textContent, corrected.revised_text);
  assert.deepEqual(h.requests(reviewPost), []);
  const resave = timers.get(h.state.saveTimer);
  assert.ok(resave, "服务端改了正在编辑的句子，应回存已确认版本");
  resave.fn();
  await tick();
  assertDraft();
  assert.equal(h.requests(reviewPost).length, 1);

  h.ctx.bus.emit("segment_stt", { batch: "A", ordinal: 3, audio_file: "3.wav", status: "running" });
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail, review_revision: 4,
    segments: h.state.detail.segments.map((seg) => ({ ...seg, stt_pending: false })),
    reviews: { 1: corrected, 2: { ...original, revised_text: "重连时的服务端台词" } },
  }));
  h.ctx.bus.emit("sse:open", { reconnect: true });
  await tick();
  assertDraft();
  const saves = h.requests(reviewPost);
  assert.deepEqual(saves.map((s) => s.base_revision), [2, 4]);
  for (const body of saves) {
    assert.deepEqual(body.manual_text_ordinals, []);
    assert.deepEqual(body.reviews, { 1: corrected, 2: original });
  }
  await h.viewport.fire("keydown", { target: input, key: "Enter" });
  await h.$("exp-save-review-btn").fire("click");
  const committed = h.requests(reviewPost).at(-1);
  assert.equal(committed.base_revision, 5);
  assert.deepEqual(committed.manual_text_ordinals, [2]);
  assert.deepEqual(committed.reviews[2], { ...original, revised_text: draft });
});

await check("P1-13 连点只启动一次 LLM 纠偏，撤销只还原实际采纳的句子", async () => {
  const h = review();
  const { state, ctx } = h;
  state.reviews[2] = {
    ordinal: 2, filename: "2.wav", label: "partial", partial_text: "识别稿",
    partial_intervals: [[0.2, 0.6]], notes: "原批注",
  };
  const endpoint = "POST /api/batches/A/llm-correct";
  const submitted = deferred();
  h.routes.set(endpoint, () => submitted.promise);
  const stale = (batch, job_id) => ctx.bus.emit("llm_correction_progress", {
    batch, job_id, status: "complete", result: { updated_count: 1, review_revision: 99,
      reviews: { 2: { ...state.reviews[2], partial_text: "无关任务的结果" } } },
  });
  const submit = llmSubmitButton(h);
  const first = submit();
  assertLocked(h, true);
  const duplicate = submit();
  await tick();
  assert.equal(h.requests(endpoint).length, 1);
  stale("A", "older");
  assert.equal(state.reviews[2].partial_text, "识别稿");
  submitted.resolve({ started: true, batch: "A", job_id: "active" });
  await Promise.all([first, duplicate]);
  assert.deepEqual(h.requests(endpoint), [{ scope: "all" }]);
  stale("B", "active");
  assert.equal(state.reviews[2].partial_text, "识别稿");
  assert.notEqual(state.reviewRevision, 99);
  assertLocked(h, false);
  assert.equal(h.$("rev-llm-correct-btn").disabled, true);
  await h.edit("新手工修改");
  state.reviews[2].notes = "纠偏期间新批注";
  const before = { ...state.reviews[2] };
  ctx.bus.emit("llm_correction_progress", {
    batch: "A", job_id: "active", status: "complete",
    result: {
      updated_count: 2, review_revision: 4,
      reviews: {
        1: { ordinal: 1, filename: "1.wav", revised_text: "过期服务端修改" },
        2: { ordinal: 2, filename: "2.wav", label: "partial", partial_text: "残句纠偏稿", notes: "原批注" },
      },
    },
  });
  assert.equal(state.reviews[1].revised_text, "新手工修改");
  assert.equal(h.$("rev-llm-correct-btn").disabled, false);
  assert.deepEqual(state.reviews[2], { ...before, partial_text: "残句纠偏稿" });
  const action = state.undoStack[state.undoStack.length - 1];
  assert.equal(action.kind, "review");
  assert.deepEqual(action.snapshot, { 2: before });
  assert.match(h.messages.at(-1).message, /Ctrl\+Z/);
  await h.undoLast();
  assert.equal(h.requests(reviewPost).at(-1).base_revision, 4);
  assert.equal(state.reviews[1].revised_text, "新手工修改");
  assert.deepEqual(state.reviews[2], before);
  assert.deepEqual(state.detail.reviews, state.reviews);
});

await check("P1-14/P2-41/P2-4 切分等待标注和选种落盘，锁定导航和参数并按 STT 队列提示", async () => {
  const h = review();
  const save = deferred();
  const seed = deferred();
  h.routes.set("POST /api/batches/A/seeds", () => seed.promise);
  h.$("rev-autonext-chk").checked = false;
  h.setCurrentSeed(false);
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
  await tick();
  assert.equal(h.requests(endpoint).length, 0);
  assertLocked(h, true);
  seed.resolve({});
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

await check("导出等待保存时无法切换人物，导出路径和筛选仍使用最初选择", async () => {
  const h = review();
  const save = deferred();
  const endpoint = "POST /api/batches/A/export";
  h.routes.set(reviewPost, () => save.promise);
  h.routes.set("POST /api/dialog/save-file", () => "C:/Alice.zip");
  h.routes.set(endpoint, () => ({ started: true }));
  await h.edit("导出前的草稿");
  h.$("exp-mode").value = "zip";
  h.$("exp-only-spk").checked = true;
  h.$("exp-speaker").value = "Alice";
  const exporting = h.$("exp-run-btn").fire("click");
  await tick();
  assert.equal(h.requests(reviewPost).length, 1);
  assertLocked(h, true);
  const other = new Control("button");
  other.dataset.spk = "Empty";
  await h.$("rev-speaker-capsules").fire("click", { target: other });
  assert.equal(h.state.activeSpeaker, "Alice");
  assert.deepEqual(h.requests("POST /api/dialog/save-file"), []);
  h.$("exp-only-spk").checked = false;
  h.$("exp-speaker").value = "Empty";
  save.resolve({});
  await exporting;
  assert.equal(h.requests("POST /api/dialog/save-file")[0].initial_file, "A_Alice_reviewed.zip");
  assert.deepEqual(h.requests(endpoint).map((p) => [p.speaker, p.speaker_label_filter]), [["Alice", "Alice"]]);
});

await check("S5-v8-3 已确认片段的边界自动识别排队或执行时拦截标准导出，仍可导出 RVC", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/export";
  const dialog = "POST /api/dialog/save-file";
  h.routes.set(dialog, () => "C:/Alice.zip");
  h.routes.set(endpoint, () => ({ started: true }));
  h.routes.set("POST /api/batches/A/stt", () => ({ started: true, queued: 1, ordinals: [1] }));
  h.state.reviews[1] = { ordinal: 1, filename: "1.wav", label: "correct" };
  h.$("exp-mode").value = "zip";
  h.$("exp-format").value = "standard";
  const exportButton = h.$("exp-run-btn");
  const assertBlocked = async () => {
    const before = h.messages.length;
    await exportButton.fire("click");
    assert.ok(h.messages.slice(before).some((m) => m.level === "warn" && /自动识别.*导出/.test(m.message)));
    assert.deepEqual(h.requests(dialog), []);
    assert.deepEqual(h.requests(endpoint), []);
    assert.equal(h.state.exportBusy, false);
  };

  const run = scheduleBoundaryStt(h, .25);
  await assertBlocked();
  await run();
  assert.equal(h.state.detail.segments[0].stt_pending, true);
  await assertBlocked();
  h.$("exp-format").value = "rvc";
  await exportButton.fire("click");
  assert.deepEqual(h.requests(endpoint).map((body) => body.export_format), ["rvc"]);
});

await check("S5-v9-1 无编辑签名的切分新句确认后仍在识别，拦截标准导出并放行 RVC", async () => {
  const h = review();
  const [source, ...others] = h.state.detail.segments;
  const left = { ...source, duration: 1.5, text: "", stt_pending: true };
  const right = { ...left, ordinal: 4, filename: "4.wav", relative: "4.wav", path: "A/4.wav", row: {} };
  h.routes.set("POST /api/batches/A/segments/split", () => ({
    created_ordinals: [1, 4], stt_queued: 2, detail: { ...h.state.detail, segments: [left, right, ...others] },
  }));
  Object.assign(h.deck, { duration: 3, _playheadSec: 1.5 });
  await h.splitCurrentSegment();
  await h.applyDecision("correct");
  assert.equal(h.state.detail.segments[0].stt_pending, true);
  assert.deepEqual(h.state.reviews[1], { ordinal: 1, filename: "1.wav", audio_rel: "1.wav", label: "correct" });

  const endpoint = "POST /api/batches/A/export";
  const dialog = "POST /api/dialog/save-file";
  h.routes.set(dialog, () => "C:/Alice.zip");
  h.routes.set(endpoint, () => ({ started: true }));
  h.$("exp-mode").value = "zip";
  h.$("exp-format").value = "standard";
  await h.$("exp-run-btn").fire("click");
  assert.ok(h.messages.some((m) => m.level === "warn" && /识别.*导出/.test(m.message)));
  assert.deepEqual(h.requests(dialog), []);
  assert.deepEqual(h.requests(endpoint), []);
  h.$("exp-format").value = "rvc";
  await h.$("exp-run-btn").fire("click");
  assert.deepEqual(h.requests(endpoint).map((body) => body.export_format), ["rvc"]);
});

app._wireBootstrapReconnect();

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

await check("运行库切换终态更新缓存，关闭再打开弹窗不重复上锁", async () => {
  const { ctx } = harness();
  const { bus, store, modal } = ctx;
  store.bootstrap = { tasks: { runtime_progress: { status: "running" } } };
  ctx.refreshBootstrap = async () => store.bootstrap;
  openRuntimeSwitchModal(ctx);
  assert.ok(modal.options.busyGuard());
  bus.emit("runtime_progress", { status: "complete", progress: 1 });
  assert.equal(store.bootstrap.tasks.runtime_progress.status, "complete");
  assert.equal(modal.options.busyGuard(), false);
  modal.handle.close();
  openRuntimeSwitchModal(ctx);
  assert.equal(modal.options.busyGuard(), false);
  assert.equal(modal.handle.footer.querySelector("#rt-confirm-btn").disabled, false);
  modal.handle.close();
});

await check("P2-9 SSE 首次连接失败后重连对账，独立导出状态优先于普通任务", async () => {
  const h = review();
  const { bus } = h.ctx;
  const opened = [];
  bus.on("sse:open", (ev) => opened.push(ev.reconnect));
  bus.emit("export_progress", { operation: "merge", status: "running" });
  h.routes.set("GET /api/jobs/state", () => ({ activity: "llm_correction", export_activity: "merge" }));
  const { EventSource, setTimeout } = globalThis;
  let retry;
  try {
    globalThis.EventSource = class extends Control { close() {} };
    globalThis.setTimeout = (run) => { retry = run; return ++timer; };
    bus.connect();
    bus._es.onerror();
    retry();
    bus._es.onopen();
  } finally {
    globalThis.setTimeout = setTimeout;
    if (EventSource === undefined) delete globalThis.EventSource;
    else globalThis.EventSource = EventSource;
  }
  await tick();
  assert.deepEqual(opened, [true]);
  assert.equal(h.requests("GET /api/jobs/state").length, 1);
  assert.equal(h.state.exportBusy, true);
  assert.equal(h.$("exp-run-btn").disabled, true);
  h.routes.set("GET /api/jobs/state", () => ({ activity: "export", export_activity: null }));
  bus.emit("sse:open", { reconnect: true });
  await tick();
  assert.equal(h.state.exportBusy, false);
  assert.equal(h.$("exp-run-btn").disabled, false);
});

async function exhaustBootstrapRetries(assertBusy) {
  const { api, bus } = app;
  const originalGet = api.get, originalTimer = window.setTimeout;
  const retries = [];
  let attempts = 0;
  try {
    window.setTimeout = (run, delay) => { retries.push({ run, delay }); return ++timer; };
    api.get = async (path) => {
      if (path !== "/api/bootstrap/state") return unexpectedRequest(path);
      attempts++;
      throw new Error("状态接口暂不可用");
    };
    bus.emit("sse:open", { reconnect: true });
    await tick();
    let lastDelay = 0;
    for (let i = 0; i < 3; i++) {
      assert.equal(retries.length, 1);
      assertBusy();
      const retry = retries.shift();
      assert.ok(retry.delay > lastDelay, "重试间隔应逐次增加");
      lastDelay = retry.delay;
      await retry.run();
      await tick();
    }
    assert.equal(attempts, 4);
    assert.equal(retries.length, 0);
  } finally {
    window.setTimeout = originalTimer;
    api.get = originalGet;
  }
}

await check("P2-10 重连探测连续失败时退避重试，耗尽后解除运行库弹窗锁定", async () => {
  const h = harness();
  const { modal, toast } = h.ctx;
  const originalBoot = app.store.bootstrap;
  try {
    app.store.bootstrap = { tasks: { runtime_progress: { status: "running" } } };
    openRuntimeSwitchModal({ ...app._ctx, modal, toast });
    const confirm = modal.handle.footer.querySelector("#rt-confirm-btn");
    await exhaustBootstrapRetries(() => {
      assert.ok(modal.options.busyGuard());
      assert.equal(confirm.disabled, true);
    });
    assert.equal(modal.options.busyGuard(), false);
    assert.equal(confirm.disabled, false);
    assert.deepEqual(modal.locks, [true, false]);
    assert.ok(h.messages.some((m) => m.level === "warn" && m.message.includes("解除锁定")));
  } finally {
    app.store.bootstrap = originalBoot;
    modal.handle?.close();
  }
});

await check("P2-6 安装重连重试耗尽或完成后查询失败，恢复扫描、部署和手动同步", async () => {
  const { store, bus } = app;
  const { activeView, bootstrap } = store;
  const running = { operation: "install", status: "running", progress: 0.3 };
  try {
    store.activeView = "setup";
    store.bootstrap = { status: "needs_setup", tasks: { bootstrap_progress: running } };
    for (const phase of ["reconnect", "complete"]) {
      const h = harness();
      renderSetupGate(h.root, {
        ...app._ctx, toast: h.ctx.toast,
        refreshBootstrap: async () => { throw new Error("完成后查询失败"); },
      });
      bus.emit("bootstrap_progress", running);
      const controls = [h.$("setup-scan-btn"), h.$("setup-install-btn")];
      const resync = h.$("setup-resync-btn");
      const assertBusy = () => {
        for (const btn of controls) assert.equal(btn.disabled, true, btn.id);
        assert.ok(resync.classList.contains("is-hidden"));
      };
      if (phase === "reconnect") {
        await exhaustBootstrapRetries(assertBusy);
      } else {
        assertBusy();
        bus.emit("bootstrap_progress", { operation: "install", status: "complete", result: { status: "ready" } });
        await tick();
        assert.match(h.$("setup-prog-msg").textContent, /完成后查询失败/);
      }
      for (const btn of [...controls, resync]) assert.equal(btn.disabled, false, btn.id);
      assert.equal(resync.classList.contains("is-hidden"), false);
      assert.match(h.$("setup-prog-msg").textContent, /重新同步状态/);
    }
  } finally {
    Object.assign(store, { activeView, bootstrap });
  }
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

  const expansion = deferred();
  h.routes.set("POST /api/media/expand-paths", () => expansion.promise);
  const dropping = view.handleNativeDrop(["C:/subs"], { zone: "targets", targetIdx: 0 });
  view.state.targets.reverse();
  expansion.resolve({ items: [{ is_dir: true, subtitle_files: ["C:/subs/manual.srt"] }] });
  await dropping;
  assert.deepEqual(selected(), ["ext:C:/b/ep.ja.srt", "ext:C:/subs/manual.srt"]);

  const picker = deferred();
  h.routes.set("POST /api/dialog/pick-folder", () => picker.promise);
  h.routes.set("POST /api/media/expand-paths", () => ({ items: [{ name: "Alice", audio_files: ["C:/a/1.wav"] }] }));
  const importing = h.$("btn-add-ref-folder").fire("click");
  await h.root.fire("click", { target: h.$("btn-add-role") });
  picker.resolve("C:/a");
  await importing;
  assert.deepEqual(view.state.roles.map((r) => r.references), [["C:/a/1.wav"], []]);
  h.$("sec-roles").focus();
  try {
    await window.fire("paste", { clipboardData: { getData: () => '"C:/b/take.opus"' } });
  } finally {
    h.$("sec-roles").blur();
  }
  assert.deepEqual(view.state.roles[1].references, ["C:/b/take.opus"]);
  assert.equal(view.state.targets.length, 2);
});

await check("分集进度不提前报完成，提取终态同步偏好并清理过期任务状态", async () => {
  const h = harness();
  const stale = deferred();
  const endpoint = "GET /api/jobs/state";
  h.routes.set(endpoint, () => stale.promise);
  const { state } = initExtractView(h.root, h.ctx);
  h.ctx.bus.emit("job_progress", { value: .4 });
  const batch = { batch_id: "A", output_dir: "output/A" };
  const complete = h.$("ext-complete-cta");
  h.ctx.bus.emit("job_episode", { ...batch, episode_index: 1, target_count: 2, accepted_count: 1 });
  assert.equal(state.job.acceptedCount, 1);
  assert.deepEqual([state.job.lastBatchId, state.job.lastOutputDir], ["", ""]);
  assert.ok(complete.classList.contains("is-hidden"));
  h.ctx.bus.emit("settings:change", { ...h.ctx.store.settings, export_sample_rate: 48000 });
  assert.equal(state.options.export_sample_rate, 16000);
  h.routes.set(endpoint, () => ({ running: false, id: "current", result: { type: "complete", ...batch } }));
  h.ctx.bus.emit("job_complete", { ...batch, accepted_count: 2 });
  assert.equal(complete.classList.contains("is-hidden"), false);
  assert.match(h.$("ext-complete-title").textContent, /批次 A 已完成/);
  assert.equal(state.options.export_sample_rate, 48000);
  await tick();
  stale.resolve({ running: true, id: "old", message: "过期轮询" });
  await tick();
  assert.equal(h.requests(endpoint).length, 2);
  assert.deepEqual([state.job.jobId, state.job.running, state.job.lastBatchId], ["current", false, "A"]);
  // 即使漏收下一任务的首条进度事件，取消和失败也必须立即清掉旧批次入口。
  h.routes.set(endpoint, () => ({ running: false, result: { type: "error" } }));
  h.ctx.bus.emit("job_error", { cancelled: true });
  assert.deepEqual([state.job.lastBatchId, state.job.lastOutputDir], ["", ""]);
  assert.ok(complete.classList.contains("is-hidden"));
  await tick();
  h.ctx.bus.emit("job_complete", { ...batch, accepted_count: 2 });
  h.ctx.bus.emit("job_error", { message: "提取失败" });
  assert.deepEqual([state.job.lastBatchId, state.job.lastOutputDir], ["", ""]);
  assert.ok(complete.classList.contains("is-hidden"));
});

await check("波形停在两端隐藏时间指示器，中键按左键定位的播放头切分", async () => {
  const h = review();
  const { deck } = h;
  const endpoint = "POST /api/batches/A/segments/split";
  h.routes.set(endpoint, () => ({ created_ordinals: [1, 2] }));
  await deck.load({ path: "A/1.wav", durationHint: 3 });
  // 调用原始绘制函数，忽略同色的左右拖柄，只记录播放头竖线。
  const needles = [];
  deck._drawHandle = () => {};
  deck._colors = { accent: "#fc0" };
  deck.ctx = {
    save() {}, restore() {}, setTransform() {}, clearRect() {}, fillRect() {}, fillText() {},
    beginPath() {}, closePath() {}, fill() {},
    moveTo(x, y) { this.start = [x, y]; },
    lineTo(x, y) { this.end = [x, y]; },
    stroke() {
      if (this.strokeStyle === deck._colors.accent && this.start[0] === this.end[0] &&
          this.start[1] === 0 && this.end[1] > 0) needles.push(this.start[0]);
    },
  };
  const draw = () => {
    needles.length = 0;
    renderWaveform.call(deck);
    return needles.slice();
  };
  assert.equal(deck.currentTime, deck.effectiveStart());
  assert.deepEqual(draw(), []);
  const middle = { pointerId: 2, button: 1, clientX: deck._secToX(2.5), clientY: 50 };
  await deck.canvas.fire("pointerdown", middle);
  assert.match(h.messages.at(-1).message, /先.*左键定位/);
  assert.deepEqual(h.requests(endpoint), []);

  const left = { pointerId: 1, button: 0, clientX: deck._secToX(1.125), clientY: 50 };
  await deck.canvas.fire("pointerdown", left);
  await deck.canvas.fire("pointerup", left);
  assert.equal(deck.currentTime, 1.125);
  assert.deepEqual(draw(), [Math.round(left.clientX) + .5]);
  await deck.canvas.fire("pointerdown", middle);
  await tick();
  assert.deepEqual(h.requests(endpoint), [{ ordinal: 1, split_time: 1.125, start_adjust: 0, end_adjust: 0 }]);
  deck.playRange(1.125, deck.effectiveEnd());
  await deck.audio.fire("ended");
  assert.equal(deck.currentTime, deck.effectiveEnd());
  assert.deepEqual(draw(), []);
});

await check("P2-34/P2-2 切句取消旧拖拽，保留已存的 10 ms 及以上红区", async () => {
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
  const saved = [[0.5, 0.51], [1.5, 1.515], [2, 2.5]];
  await deck.load({ path: "next.wav", durationHint: 3, intervals: [...saved, [2.8, 2.809]] });
  assert.equal(deck._dragKind, null);
  assert.equal(canvas.hasPointerCapture(7), false);
  await canvas.fire("pointerup", { ...pointer, clientX: 400 });
  assert.deepEqual(changes, []);
  assert.deepEqual(deck.intervals, saved);
  assert.deepEqual(computeKeepSegments(3, deck.intervals), [[0, 0.5], [0.51, 1.5], [1.515, 2], [2.5, 3]]);
  deck.setIntervals([]);
  assert.deepEqual(computeKeepSegments(3, deck.intervals), [[0, 3]]);

  deck.setBoundaryDeltas(.25, -.1);
  deck.callbacks.onBoundaryChange = (...deltas) => changes.push(deltas);
  const left = { ...pointer, clientX: deck._secToX(.25) };
  const other = { ...pointer, pointerId: 8, clientX: deck._secToX(2.9) };
  await canvas.fire("pointerdown", left);
  await canvas.fire("pointermove", { ...left, buttons: 1, clientX: deck._secToX(.75) });
  assert.equal(deck.leftDelta, .75);
  await canvas.fire("pointerdown", other);
  await canvas.fire("pointerup", other);
  assert.equal(deck._dragKind, "left");
  assert.equal(canvas.hasPointerCapture(8), false);
  await canvas.fire("pointercancel", left);
  assert.deepEqual([deck.leftDelta, deck.rightDelta, deck._dragKind], [.25, -.1, null]);
  assert.equal(canvas.hasPointerCapture(7), false);
  assert.deepEqual(changes, []);

  const slices = [];
  deck.callbacks.getMediaSliceUrl = (...args) => { slices.push(args); return "slice"; };
  deck.callbacks.fetchPeaks = async (path, bins, start, end) => {
    slices.push([path, start, end]);
    return { ...peaks(), start, end };
  };
  await deck.load({ path: "long.wav", durationHint: 110, contextPad: 30,
    context: { available: true, stem_path: "stem.wav", core_start: 2, core_end: 112, stem_duration: 200, max_pad: 30 } });
  assert.deepEqual(slices, [["stem.wav", 0, 120], ["stem.wav", 0, 120]]);
  assert.deepEqual([deck.duration, deck.effPadLeft, deck.effPadRight], [110, 2, 8]);
});

await check("S5-4 已确认片段缩回原窗口时拒绝不足 0.20 秒或倒置的边界", async () => {
  const h = review();
  h.state.detail.segments[0].context = {
    available: true, stem_path: "A/stem.wav", core_start: 4, core_end: 7, stem_duration: 12, default_pad: 3,
  };
  const input = h.$("wave-pad-input");
  for (const left of [2.9, 3.1]) {
    const bounds = { left_delta: left, right_delta: 1 };
    h.state.reviews[1] = { ordinal: 1, filename: "1.wav", label: "correct", boundary_adjust: { ...bounds } };
    h.selectSegment(0, false);
    assert.equal(h.state.activeContextPad, 3);
    input.value = "0";
    await input.fire("change");
    assert.match(h.messages.at(-1).message, /0\.20/);
    assert.deepEqual([h.state.activeContextPad, input.value], [3, "3"]);
    assert.deepEqual(h.state.reviews[1].boundary_adjust, bounds);
  }
  h.onDeactivate();
  await tick();
  assert.deepEqual(h.requests(reviewPost), []);
});

await check("补录按有效音频时长限制在 60 秒，按钮和提交入口均拦截超长选区", async () => {
  const h = review();
  const create = h.$("btn-span-create");
  h.deck.duration = 90;
  for (const end of [60, 60.01]) {
    h.deck.spanSelect = [0, end];
    h.deck.callbacks.onSpanSelectChange(h.deck.spanSelect);
    assert.equal(create.disabled, end > 60);
  }
  await create.fire("click");
  assert.ok(h.messages.some((m) => m.level === "warn" && /不能超过 60/.test(m.message)));
  assert.deepEqual(h.requests("POST /api/batches/A/segments/create"), []);
});

await check("剪除后保留的干净语音不足 0.35 秒时禁用按钮，直接触发也不提交", async () => {
  const h = review();
  h.state.reviews[1] = { ordinal: 1, filename: "1.wav", label: "partial", partial_intervals: [[0, 1], [2, 3]] };
  h.selectSegment(0, false);
  await tick();
  const button = h.$("btn-span-excise");
  const select = (end) => {
    h.deck.spanSelect = [1, end];
    h.deck.callbacks.onSpanSelectChange(h.deck.spanSelect);
  };
  select(1.65);
  assert.equal(button.disabled, false);
  select(1.66);
  assert.equal(button.disabled, true);
  assert.match(button.title, /不足 0\.35/);
  select(2);
  assert.equal(button.disabled, true);
  assert.match(button.title, /全部落入混入污染区间/);
  await button.fire("click");
  assert.deepEqual(h.messages.at(-1), { level: "warn", message: button.title });
  assert.deepEqual(h.requests("POST /api/batches/A/segments/excise"), []);
});

await check("剪除请求失败保留原音 STT 挂起状态，标准导出仍被拦截", async () => {
  const h = review();
  const seg = h.state.detail.segments[0];
  h.state.reviews[1] = { ordinal: 1, filename: "1.wav", label: "correct" };
  h.ctx.bus.emit("segment_stt", { batch: "A", ordinal: 1, audio_file: "1.wav", status: "running" });
  assert.equal(seg.stt_pending, true);
  const excise = "POST /api/batches/A/segments/excise";
  h.routes.set(excise, () => { throw new Error("音频写入失败"); });
  Object.assign(h.deck, { duration: 3, spanSelect: [1, 2] });
  await h.$("btn-span-excise").fire("click");
  assert.equal(h.requests(excise).length, 1);
  assert.match(h.messages.at(-1).message, /剪除区间失败.*音频写入失败/);
  assert.equal(seg.stt_pending, true);
  h.$("exp-mode").value = "zip";
  h.$("exp-format").value = "standard";
  await h.$("exp-run-btn").fire("click");
  assert.match(h.messages.at(-1).message, /识别.*导出/);
  assert.deepEqual(h.requests("POST /api/dialog/save-file"), []);
  assert.deepEqual(h.requests("POST /api/batches/A/export"), []);
});

await check("S5-P1-07 带目录的 STT 事件不能按同名文件写入其他人物", async () => {
  const h = review();
  const seg = h.state.detail.segments[0];
  Object.assign(seg, { path: "A/Alice/1.wav", relative: "Alice/1.wav" });
  const event = { batch: "A", ordinal: 1, status: "done", audio_file: "Bob/1.wav", text: "Bob 的台词" };
  h.ctx.bus.emit("segment_stt", event);
  assert.equal(seg.text, "台词1");
  h.ctx.bus.emit("segment_stt", { ...event, audio_file: "Alice\\1.wav", text: "Alice 的台词" });
  assert.equal(seg.text, "Alice 的台词");
});

await check("强制重识返回空串清除行内旧词，Alt 单击只补该句", async () => {
  const h = review();
  const [first, second] = h.state.detail.segments;
  Object.assign(first, { raw_text: first.text, whisper_text: first.text });
  Object.assign(first.row, { text: first.text, whisper_text: first.text });
  h._applyBatchDetail({ ...h.state.detail, segments: [first, second] }, { keepOrdinal: 1 });
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, ({ ordinals }) => ({ started: true, queued: ordinals.length, ordinals }));
  const button = h.$("rev-run-stt-btn");
  await button.fire("click", { altKey: true, shiftKey: true });
  await tick();
  assert.deepEqual(h.requests(endpoint)[0], { scope: "all_missing", ordinals: [1, 2], force: true });
  for (const [seg, text] of [[first, ""], [second, "有台词"]]) {
    h.ctx.bus.emit("segment_stt", { batch: "A", ordinal: seg.ordinal, audio_file: seg.relative, status: "done", text });
  }
  assert.equal(first.stt_pending, false);
  assert.deepEqual([first.text, first.raw_text, first.whisper_text, first.row.text, first.row.whisper_text],
    ["", "", "", "", ""]);
  assert.equal(h.preview(), "(无文本)");
  assert.equal(button.textContent, "识别字幕");
  await button.fire("click", { altKey: true });
  await tick();
  assert.deepEqual(h.requests(endpoint).slice(1), [{ scope: "all_missing", ordinals: [1] }]);
});

await check("普通重识清除旧拼接自动稿，显式清空新词后可直接点击识别字幕", async () => {
  const h = review();
  const auto = { ordinal: 1, filename: "1.wav", label: "correct", revised_text: "旧拼",
    boundary_stt_auto: true, stt_edit_sig: "" };
  h._applyBatchDetail({ ...h.state.detail, reviews: { 1: auto }, review_revision: 2 },
    { keepSpeaker: true, keepOrdinal: 1 });
  const button = h.$("rev-run-stt-btn");
  assert.equal(h.preview(), "旧拼");
  h.ctx.bus.emit("segment_stt", { batch: "A", ordinal: 1, audio_file: "1.wav", status: "done",
    text: "新词", audio_sig: "", cleared_auto_override: true, review_revision: 3 });
  for (const reviews of [h.state.reviews, h.state.detail.reviews]) {
    assert.deepEqual(reviews[1], { ordinal: 1, filename: "1.wav", label: "correct" });
  }
  assert.equal(h.state.reviewRevision, 3);
  assert.equal(h.state.detail.segments[0].text, "新词");
  assert.equal(h.preview(), "新词");
  assert.equal(button.classList.contains("is-hidden"), false);
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "识别字幕");

  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
  await h.edit("");
  assert.equal(button.classList.contains("is-hidden"), false);
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "识别字幕");
  await button.fire("click");
  await tick();
  assert.equal(h.requests(reviewPost).at(-1).reviews[1].revised_text, "");
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1 }]);
});

await check("S5-v9-6 双击行内编辑后只输入空格，按 Enter 将清空的台词以空串保存", async () => {
  const h = review();
  await h.edit("   ");
  assert.equal(h.state.reviews[1].revised_text, "");
  await h.$("exp-save-review-btn").fire("click");
  const [saved] = h.requests(reviewPost);
  assert.deepEqual(saved.manual_text_ordinals, [1]);
  assert.equal(saved.reviews[1].revised_text, "");
});

await check("单击重识当前句，Alt 只补缺词，Alt+Shift 重识全部可选句并保护新草稿", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  const button = h.$("rev-run-stt-btn");
  const { segments } = h.state.detail;
  Object.assign(segments[1], { text: "", speaker_label: "Empty" });
  segments[2].text = "";
  segments.push({ ...segments[2], ordinal: 4, filename: "4.wav", relative: "4.wav", path: "A/4.wav", stt_pending: true });
  const reviews = {
    1: { ordinal: 1, filename: "1.wav", label: "correct", revised_text: "原手工稿" },
    3: { ordinal: 3, filename: "3.wav", label: "wrong" },
  };
  h._applyBatchDetail({ ...h.state.detail, reviews, review_revision: 2 }, { keepOrdinal: 1 });
  h.routes.set(endpoint, ({ ordinal, ordinals = [ordinal] }) => ({ started: true, queued: ordinals.length, ordinals }));
  h.routes.set(reviewPost, ({ base_revision }) => ({ review_revision: base_revision + 1 }));
  const event = { batch: "A", ordinal: 1, audio_file: "1.wav", audio_sig: "" };
  assert.equal(h.preview(), "原手工稿");
  await button.fire("click");
  await tick();
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1 }]);
  assert.equal(segments[0].stt_pending, true);
  h.ctx.bus.emit("segment_stt", { ...event, status: "done", text: "本句重识结果",
    cleared_revised_override: true, review_revision: 3 });
  for (const map of [h.state.reviews, h.state.detail.reviews]) {
    assert.deepEqual(map[1], { ordinal: 1, filename: "1.wav", label: "correct" });
  }
  assert.equal(h.state.reviewRevision, 3);
  assert.equal(h.preview(), "本句重识结果");

  await button.fire("click", { altKey: true });
  await tick();
  assert.deepEqual(h.requests(endpoint)[1], { scope: "all_missing", ordinals: [2] });
  h.ctx.bus.emit("segment_stt", { batch: "A", ordinal: 2, audio_file: "2.wav", status: "done", text: "补词" });
  await h.edit("强制重识前保存的台词");
  await button.fire("click", { altKey: true, shiftKey: true });
  await tick();
  assert.deepEqual(h.requests(endpoint).slice(2), [{ scope: "all_missing", ordinals: [1, 2], force: true }]);
  assert.deepEqual(segments.map((s) => Boolean(s.stt_pending)), [true, true, false, true]);
  assert.equal(h.requests(reviewPost)[0].reviews[1].revised_text, "强制重识前保存的台词");
  h.ctx.bus.emit("segment_stt", { ...event, status: "running" });
  await h.edit("识别期间的新草稿");
  h.ctx.bus.emit("segment_stt", { ...event, status: "done", text: "迟到的重识结果",
    cleared_revised_override: true, review_revision: 5 });
  assert.equal(segments[0].text, "迟到的重识结果");
  assert.equal(h.preview(), "识别期间的新草稿");
  await h.$("exp-save-review-btn").fire("click");
  const saved = h.requests(reviewPost).at(-1);
  assert.equal(saved.base_revision, 5);
  assert.equal(saved.reviews[1].revised_text, "识别期间的新草稿");
});

await check("全部人物视图清空错词后取消确认，保存仍保留显式空台词", async () => {
  const h = reviewWithShortcuts();
  const confirmed = { ordinal: 1, filename: "1.wav", audio_rel: "1.wav", label: "correct" };
  h.state.detail.segments[0].text = "原始错词";
  h._applyBatchDetail({ ...h.state.detail, reviews: { 1: confirmed } }, { keepOrdinal: 1 });
  assert.equal(h.state.speakerFilterMode, "all");
  assert.equal(h.preview(), "原始错词");
  await h.edit("");
  await h.$("exp-save-review-btn").fire("click");
  assert.deepEqual(h.requests(reviewPost)[0].reviews[1], { ...confirmed, revised_text: "" });
  h.keydown({ key: "1", preventDefault() {} });
  await h.$("exp-save-review-btn").fire("click");
  const draft = { ordinal: 1, filename: "1.wav", audio_rel: "1.wav", revised_text: "" };
  assert.deepEqual(h.state.reviews[1], draft);
  assert.deepEqual(h.requests(reviewPost)[1].reviews[1], draft);
  assert.equal(h.preview(), "(无文本)");
});

await check("S5-P1-08 边界不变时自动识别保护已保存的人工稿，手动重识允许覆盖", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
  const event = boundarySttForFirstSegment(h);
  await h.edit("已确认的人工稿");
  await h.$("exp-save-review-btn").fire("click");
  assert.equal(h.sync.manualTextCount, 0);
  // 另两句缺稿时，Shift 点击补跑按钮会显式指定当前句。
  for (const seg of h.state.detail.segments.slice(1)) seg.text = "";
  h.deck.callbacks.onBoundaryChange(.1, 0);
  await h.$("exp-save-review-btn").fire("click");
  assert.equal(h.stt.pendingJobCount, 0);
  assert.deepEqual(h.requests(endpoint), []);
  h.ctx.bus.emit("segment_stt", { ...event, auto: true });
  assert.equal(h.state.reviews[1].revised_text, "已确认的人工稿");
  const button = h.$("rev-run-stt-btn");
  assert.equal(button.disabled, false);
  await button.fire("click", { shiftKey: true });
  await tick();
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1 }]);
  h.ctx.bus.emit("segment_stt", { ...event, text: "手动重识结果" });
  assert.equal(h.state.reviews[1].revised_text, "手动重识结果");
  assert.equal(h.state.reviews[1].boundary_stt_auto, true);
});

function captureTimers(run) {
  const timers = new Map();
  const originalTimer = window.setTimeout;
  try {
    window.setTimeout = (fn, delay) => { timers.set(++timer, { fn, delay }); return timer; };
    return { result: run(), timers };
  } finally {
    window.setTimeout = originalTimer;
  }
}

function scheduleBoundaryStt(h, left) {
  const { timers } = captureTimers(() => h.deck.callbacks.onBoundaryChange(left, 0));
  const seg = h.state.detail.segments[h.state.currentSegIndex];
  const key = sttKey(h.state.currentBatch, seg.relative, seg.ordinal);
  const scheduled = timers.get(h.stt.getTimerId(key));
  assert.equal(scheduled?.delay, 450);
  return scheduled.fn;
}

await check("改变句子边界后旧人工稿失效并重识，Ctrl+Z 同时恢复原边界和人工稿", async () => {
  const h = reviewWithShortcuts();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
  const event = boundarySttForFirstSegment(h);
  await h.edit("原边界人工稿");
  await h.$("exp-save-review-btn").fire("click");
  const original = h.requests(reviewPost).at(-1).reviews[1];
  const run = scheduleBoundaryStt(h, .3);
  assert.equal(h.state.reviews[1].revised_text, undefined);
  await run();
  const trimmed = h.requests(reviewPost).at(-1);
  assert.deepEqual(trimmed.manual_text_ordinals, []);
  assert.deepEqual(trimmed.reviews[1], {
    ordinal: 1, filename: "1.wav", audio_rel: "1.wav", boundary_adjust: { left_delta: .3, right_delta: 0 },
  });
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1, auto: true }]);
  h.ctx.bus.emit("segment_stt", {
    ...event, auto: true, edit_sig: JSON.stringify([false, .3, 0, []]), text: "新边界自动稿",
  });
  assert.equal(h.preview(), "新边界自动稿");
  assert.equal(h.state.reviews[1].boundary_stt_auto, true);

  h.keydown({ key: "z", ctrlKey: true, preventDefault() {} });
  await tick();
  const restored = h.requests(reviewPost).at(-1);
  assert.deepEqual(restored.reviews[1], original);
  assert.deepEqual(restored.manual_text_ordinals, [1]);
  assert.equal(h.preview(), "原边界人工稿");
  assert.equal(h.stt.pendingJobCount, 0);
});

await check("S5-v9-5 调完边界后按 Backspace 取消确认，原防抖定时器仍会触发自动识别", async () => {
  const h = reviewWithShortcuts();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
  h.state.activeSpeaker = ""; // 在全部人物视图中用 Backspace 取消确认。
  h.state.reviews[1] = { ordinal: 1, filename: "1.wav", label: "correct" };
  const run = scheduleBoundaryStt(h, .25);
  const key = sttKey("A", "1.wav", 1);
  const timerId = h.stt.getTimerId(key);
  h.keydown({ key: "Backspace", preventDefault() {} });
  assert.equal(h.state.reviews[1].label, undefined);
  assert.equal(h.stt.getTimerId(key), timerId);
  await run();
  assert.deepEqual(h.requests(reviewPost)[0].reviews[1].boundary_adjust, { left_delta: .25, right_delta: 0 });
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1, auto: true }]);
});

await check("迟到的原音取消事件不能清除正在运行的边界编辑 STT", async () => {
  const h = review();
  const seg = h.state.detail.segments[0];
  const key = sttKey("A", seg.relative, seg.ordinal);
  const sig = JSON.stringify([false, .25, 0, []]);
  h.routes.set("POST /api/batches/A/stt", () => ({ started: true, queued: 1, ordinals: [1] }));
  await scheduleBoundaryStt(h, .25)();
  assertRunningEditStt(h, key, false, sig);
  assert.equal(seg.stt_pending, true);
  h.ctx.bus.emit("segment_stt", { batch: "A", ordinal: 1, audio_file: "1.wav", status: "cancelled" });
  assertRunningEditStt(h, key, false, sig);
  assert.equal(seg.stt_pending, true);
});

await check("共用 WAV 时 Shift 和边界自动识别都只更新第二句及其编辑语种", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, ({ ordinal }) => ({ started: true, queued: 1, ordinals: [ordinal] }));
  const [first, second] = h.state.detail.segments;
  Object.assign(second, { path: first.path, relative: first.relative, filename: first.filename });
  second.row.language = "zh";
  const event = { ...boundarySttForFirstSegment(h), ordinal: 2, text: "第二句手动重识" };
  const key = sttKey("A", second.relative, 2);
  h.selectSegment(1, false);
  h.deck.callbacks.onBoundaryChange(.1, 0);
  await h.$("rev-run-stt-btn").fire("click", { shiftKey: true });
  await tick();
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 2 }]);
  assertRunningEditStt(h, key, true, event.edit_sig);
  assert.equal(second.stt_pending, true);
  assert.ok(!first.stt_pending);
  h.ctx.bus.emit("segment_stt", { ...event, auto: false });
  assert.equal(h.state.reviews[2].revised_text, event.text);
  assert.equal(h.state.reviews[1].revised_text, undefined);

  const run = scheduleBoundaryStt(h, .2);
  await run();
  assert.deepEqual(h.requests(endpoint).slice(1), [{ scope: "current", ordinal: 2, auto: true }]);
  const sig = JSON.stringify([false, .2, 0, []]);
  assertRunningEditStt(h, key, false, sig);
  assert.equal(h.$("rev-lang-pill").textContent, "ZH");
  h.ctx.bus.emit("segment_stt", {
    ...event, auto: true, edit_sig: sig, text: "第二句自动稿", language: "ja", language_sig: sig, stt_edit_sig: sig,
  });
  const saved = h.state.reviews[2];
  assert.deepEqual([saved.revised_text, saved.language, saved.language_sig, saved.stt_edit_sig],
    ["第二句自动稿", "ja", sig, sig]);
  assert.deepEqual(h.state.detail.reviews[2], saved);
  assert.equal(h.$("rev-lang-pill").textContent, "JA");
  assert.equal(h.$("rev-lang-pill").classList.contains("is-hidden"), false);
  assert.equal(h.state.reviews[1].revised_text, undefined);
  assert.equal(h.stt.activePendingCount, 0);
});

await check("切批前提交防抖中的自动 STT，切回后按手动事件覆盖原已保存稿", async () => {
  const h = review();
  const event = boundarySttForFirstSegment(h);
  h.state.reviews[1].revised_text = "已保存手工稿";
  const batchA = h.state.detail;
  const endpoint = "POST /api/batches/A/stt";
  const auto = deferred();
  h.routes.set(endpoint, (body) => body.auto ? auto.promise : { started: true, queued: 1, ordinals: [1] });
  h.routes.set("GET /api/batches/A", () => batchA);
  h.routes.set("GET /api/batches/B", () => ({
    name: "B", segments: [], speakers: [], reviews: {}, manifest: {}, seed_overrides: {},
  }));
  await h.triggerBatchStt("current", 1);
  h.selectSegment(1, false);
  const delayed = scheduleBoundaryStt(h, .2);
  const switching = h.loadBatchDetail("B");
  await tick();
  assert.equal(h.requests(reviewPost)[0].reviews[2].boundary_adjust.left_delta, .2);
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1 }, { scope: "current", ordinal: 2, auto: true }]);
  assert.equal(h.requests("GET /api/batches/B").length, 0);
  auto.resolve({ started: true, queued: 1, ordinals: [2] });
  assert.equal(await switching, true);
  await delayed();
  assert.equal(h.requests(endpoint).length, 2);
  assert.equal(await h.loadBatchDetail("A", { keepOrdinal: 1 }), true);
  assert.equal(h.stt.activePendingCount, 0);
  assert.equal(h.state.reviews[1].revised_text, "已保存手工稿");
  h.ctx.bus.emit("segment_stt", { ...event, auto: false, text: "切回后的手动重识稿" });
  assert.equal(h.state.reviews[1].revised_text, "切回后的手动重识稿");
  assert.equal(h.preview(), "切回后的手动重识稿");
});

await check("S5-v9-4 切回批次时识别先于详情返回，回放完成事件并清除过期的等待状态", async () => {
  const h = review();
  const batchA = h.state.detail;
  Object.assign(batchA.segments[0], { text: "", stt_pending: true });
  h.routes.set("GET /api/batches/B", () => ({
    ...batchA, name: "B", segments: [{ ...batchA.segments[0], path: "B/1.wav", row: {}, text: "B 的台词", stt_pending: false }],
  }));
  assert.equal(await h.loadBatchDetail("B"), true);

  const detail = deferred();
  h.routes.set("GET /api/batches/A", () => detail.promise);
  const loading = h.loadBatchDetail("A", { keepOrdinal: 1 });
  await tick();
  assert.equal(h.requests("GET /api/batches/A").length, 1);
  assert.equal(h.state.loadingBatch, "A");
  h.ctx.bus.emit("segment_stt", {
    batch: "A", ordinal: 1, audio_file: "1.wav", status: "done", text: "A 的新台词",
  });
  assert.equal(h.state.detail.segments[0].text, "B 的台词");
  detail.resolve(batchA);
  assert.equal(await loading, true);
  const restored = h.state.detail.segments[0];
  assert.equal(restored.stt_pending, false);
  assert.equal(restored.text, "A 的新台词");
  assert.equal(h.preview(), "A 的新台词");
});

await check("S5-2 边界自动识别后按 0 保存重置，Ctrl+Z 恢复带签名的自动稿", async () => {
  const h = reviewWithShortcuts();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
  h.selectSegment(0, false);
  const run = scheduleBoundaryStt(h, .1);
  await run();
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1, auto: true }]);
  const sig = JSON.stringify([false, .1, 0, []]);
  h.ctx.bus.emit("segment_stt", {
    status: "done", batch: "A", ordinal: 1, audio_file: "1.wav", target_field: "revised_text",
    auto: true, text: "裁剪后自动稿", edit_sig: sig, stt_edit_sig: sig, language: "ja", language_sig: sig,
  });
  assert.equal(h.state.reviews[1].boundary_stt_auto, true);
  h.keydown({ key: "0", preventDefault() {} });
  await tick();
  assert.equal(h.requests(reviewPost).at(-1).reviews[1], undefined);
  h.keydown({ key: "z", ctrlKey: true, preventDefault() {} });
  await tick();
  const restored = h.requests(reviewPost).at(-1);
  assert.deepEqual(restored.manual_text_ordinals, []);
  assert.deepEqual(restored.reviews[1].boundary_adjust, { left_delta: .1, right_delta: 0 });
  assert.equal(restored.reviews[1].revised_text, "裁剪后自动稿");
  assert.equal(restored.reviews[1].boundary_stt_auto, true);
  assert.equal(restored.reviews[1].stt_edit_sig, sig);
  assert.equal(h.stt.pendingJobCount, 0);
});

await check("S5-v8-2 按 0 重置边界或删空混入区间后，仅无原字幕的句子补跑原音 STT", async () => {
  const endpoint = "POST /api/batches/A/stt";
  for (const resetBounds of [true, false]) {
    for (const text of ["", "已有原字幕"]) {
      const h = reviewWithShortcuts();
      const seg = h.state.detail.segments[0];
      seg.text = text;
      h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [seg.ordinal] }));
      if (resetBounds) boundarySttForFirstSegment(h);
      else h.state.reviews[1] = segmentedPartialReview();
      h.selectSegment(0, false);
      if (resetBounds) h.keydown({ key: "0", preventDefault() {} });
      else h.deck.callbacks.onIntervalsChange([]);
      await tick();
      const context = (resetBounds ? "重置边界" : "清空混入") + (text ? "，有原字幕" : "，无原字幕");
      assert.equal(h.state.reviews[1], undefined, context);
      assert.equal(h.stt.timerCount, text ? 0 : 1, context);
      // 离页立即执行已排队的任务，核对发出的请求确实针对原音。
      h.onDeactivate();
      await tick();
      assert.deepEqual(h.requests(endpoint), text ? [] : [{ scope: "current", ordinal: seg.ordinal }], context);
    }
  }
});

await check("行内编辑切到保留段台词，新增混入区间后清除未保存的旧人工稿并重识", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
  h._applyBatchDetail(h.state.detail, { keepSpeaker: true, keepOrdinal: 1 });
  assert.match(h.row().querySelector(".seg-text-preview").getAttribute("title"), /双击修改台词/);
  h.deck.callbacks.onIntervalsChange([[.6, 1]]);
  assert.match(h.row().querySelector(".seg-text-preview").getAttribute("title"), /双击修改保留段台词/);
  const draft = "第一句 ;; 第二句";
  const input = await h.beginEdit();
  assert.equal(input.value, "");
  assert.match(input.getAttribute("placeholder"), /;;/);
  await h.typeText(input, draft);
  await h.viewport.fire("keydown", { target: input, key: "Enter" });
  assert.equal(h.preview(), draft);
  assert.ok(h.sync.hasManualText(1));
  const intervals = [[.6, 1], [1.8, 2.2]];
  h.deck.callbacks.onIntervalsChange(intervals);
  assert.equal(h.state.reviews[1].partial_text, "");
  assert.equal(h.sync.hasManualText(1), false);
  h.onDeactivate();
  await tick();
  const saved = h.requests(reviewPost).at(-1);
  assert.deepEqual(saved.manual_text_ordinals, []);
  assert.deepEqual(saved.reviews[1].partial_intervals, intervals);
  assert.equal(saved.reviews[1].partial_text, "");
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1, auto: true }]);
});

await check("S5-v8-6 部分混入弹窗改用波形拖拽标记后仍能拖动边界手柄", async () => {
  const h = review();
  h.selectSegment(0, false);
  await h.applyDecision("partial");
  const { handle, options } = h.ctx.modal;
  const wave = options.footerButtons.find((button) => button.label === "改用波形拖拽标记");
  await wave.onClick(handle);
  assert.equal(h.ctx.modal.isOpen(), false);
  assert.equal(h.state.markMode, false);
  assert.equal(h.deck.markMode, false);

  const canvas = h.$("wave-canvas");
  const left = { pointerId: 1, button: 0, clientX: h.deck._secToX(0), clientY: 50 };
  await canvas.fire("pointerdown", left);
  await canvas.fire("pointermove", { ...left, buttons: 1, clientX: h.deck._secToX(.75) });
  assert.equal(h.deck.leftDelta, .75);
  await canvas.fire("pointercancel", left);
});

await check("S5-v8-1 按 3 原样应用部分混入，保留毫秒级区间和手填台词，不标脏或保存", async () => {
  const h = reviewWithShortcuts();
  const text = "手填前段\n手填后段";
  const original = {
    ordinal: 1, filename: "1.wav", label: "partial", partial_intervals: [[1.234, 1.876]], partial_text: text,
  };
  h.state.reviews[1] = original;
  h.selectSegment(0, false);
  const dirtySeq = h.state.reviewDirtySeq;
  h.keydown({ key: "3", preventDefault() {} });
  const { handle, options } = h.ctx.modal;
  assert.equal(handle.body.querySelector("#pm-text").value, text);
  await options.footerButtons.at(-1).onClick(handle);
  assert.equal(h.ctx.modal.isOpen(), false);
  assert.equal(h.state.reviews[1], original);
  assert.deepEqual(original.partial_intervals, [[1.234, 1.876]]);
  assert.equal(original.partial_text, text);
  assert.equal(h.state.reviewDirtySeq, dirtySeq);
  assert.equal(h.sync.dirtyOrdCount, 0);
  assert.equal(h.sync.manualTextCount, 0);
  assert.equal(h.state.saveTimer, null);
  assert.equal(h.stt.pendingJobCount, 0);
  assert.deepEqual(h.requests(reviewPost), []);
  assert.deepEqual(h.requests("POST /api/batches/A/stt"), []);
});

await check("S5-v9-3 按 3 打开部分混入弹窗后收到识别结果，原样应用不覆盖后台新台词", async () => {
  const h = reviewWithShortcuts();
  const prev = segmentedPartialReview();
  const sig = JSON.stringify([true, 0, 0, prev.partial_intervals]);
  h.state.reviews[1] = { ...prev, partial_stt_auto: true, stt_edit_sig: sig };
  h.selectSegment(0, false);
  h.keydown({ key: "3", preventDefault() {} });
  const { handle, options } = h.ctx.modal;
  assert.equal(handle.body.querySelector("#pm-text").value, prev.partial_text);
  const parts = [{ start: 0, end: 1, text: "新前段" }, { start: 2, end: 3, text: "新后段" }];
  const text = parts.map((part) => part.text).join("\n");
  h.ctx.bus.emit("segment_stt", {
    batch: "A", ordinal: 1, audio_file: "1.wav", status: "done", target_field: "partial_text",
    auto: true, edit_sig: sig, text, partial_texts: parts,
  });
  assert.equal(h.state.reviews[1].partial_text, text);
  const dirtySeq = h.state.reviewDirtySeq;
  await options.footerButtons.at(-1).onClick(handle);
  assert.equal(h.ctx.modal.isOpen(), false);
  assert.deepEqual(h.state.reviews[1], {
    ...prev, partial_text: text, partial_texts: parts, partial_stt_auto: true, stt_edit_sig: sig,
  });
  assert.equal(h.state.reviewDirtySeq, dirtySeq);
  assert.equal(h.sync.manualTextCount, 0);
  assert.deepEqual(h.requests(reviewPost), []);
});

await check("部分混入弹窗原区间保留逐段稿，调整区间时只保留同次显式填写的新台词", async () => {
  const h = review();
  const original = segmentedPartialReview();
  h.state.reviews[1] = original;
  const keep = await partialIntervalSubmit(h, "1-2");
  await keep();
  assert.deepEqual(h.state.reviews[1].partial_texts, original.partial_texts);
  const adjust = await partialIntervalSubmit(h, "0.8-1.9");
  const field = h.ctx.modal.handle.body.querySelector("#pm-text");
  assert.equal(field.tagName, "TEXTAREA");
  assert.equal(field.defaultValue, original.partial_text);
  assert.equal(field.value, original.partial_text);
  field.value = "新前段\n新后段";
  await adjust();
  assert.equal(h.stt.pendingJobCount, 0);
  await h.$("exp-save-review-btn").fire("click");
  const saved = h.requests(reviewPost).at(-1);
  assert.deepEqual(saved.manual_text_ordinals, [1]);
  assert.deepEqual(saved.reviews[1].partial_intervals, [[.8, 1.9]]);
  assert.equal(saved.reviews[1].partial_text, "新前段\n新后段");
  assert.equal(saved.reviews[1].partial_texts, undefined);
});

await check("S5-3 弹窗只改混入区间时清除预填的人工稿或自动稿并重新识别", async () => {
  for (const automatic of [false, true]) {
    const h = review();
    const endpoint = "POST /api/batches/A/stt";
    h.routes.set(endpoint, () => ({ started: true, queued: 1, ordinals: [1] }));
    const original = segmentedPartialReview();
    if (automatic) Object.assign(original, {
      partial_stt_auto: true, stt_edit_sig: JSON.stringify([true, 0, 0, original.partial_intervals]),
    });
    h.state.reviews[1] = original;
    const submit = await partialIntervalSubmit(h, "0.8-1.9");
    assert.equal(h.ctx.modal.handle.body.querySelector("#pm-text").value, original.partial_text);
    await submit();
    h.onDeactivate();
    await tick();
    const saved = h.requests(reviewPost).at(-1);
    assert.deepEqual(saved.manual_text_ordinals, []);
    const item = saved.reviews[1];
    assert.deepEqual(item.partial_intervals, [[.8, 1.9]]);
    assert.equal(item.partial_text, "");
    assert.equal(item.partial_texts, undefined);
    assert.equal(item.partial_stt_auto, undefined);
    assert.equal(item.stt_edit_sig, undefined);
    assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1, auto: true }]);
  }
});

await check("部分混入重置边界时保留红区，清空过期自动稿和整句人工稿", async () => {
  const h = review();
  h.state.reviews[1] = {
    ordinal: 1, filename: "1.wav", label: "partial", partial_intervals: [[2, 3]], revised_text: "整句人工稿",
    boundary_adjust: { left_delta: .1, right_delta: 0 }, partial_stt_auto: true, partial_text: "旧保留段",
    partial_texts: [{ start: .1, end: 2, text: "旧保留段" }], stt_edit_sig: JSON.stringify([true, .1, 0, [[2, 3]]]),
  };
  h.selectSegment(0, false);
  await h.$("tp-reset-bounds").fire("click");
  await tick();
  assert.deepEqual(h.state.reviews[1], {
    ordinal: 1, filename: "1.wav", audio_rel: "1.wav", label: "partial", partial_intervals: [[2, 3]],
    partial_text: "",
  });
  assert.equal(h.stt.pendingJobCount, 1);
  assert.deepEqual(h.requests(reviewPost)[0].reviews[1], h.state.reviews[1]);
  const input = await h.beginEdit();
  assert.equal(input.value, "");
  await h.viewport.fire("keydown", { target: input, key: "Escape" });
});

await check("自动 STT 等待边界保存期间输入人工稿，保存完成后放弃识别", async () => {
  const h = review();
  const save = deferred();
  h.routes.set(reviewPost, () => save.promise);
  const run = scheduleBoundaryStt(h, .1);
  const pending = run();
  await tick();
  assert.equal(h.requests(reviewPost)[0].reviews[1].boundary_adjust.left_delta, .1);
  await h.edit("改边界后的手工稿");
  save.resolve({ review_revision: 1 });
  await pending;
  assert.deepEqual(h.requests("POST /api/batches/A/stt"), []);
  assert.equal(h.state.reviews[1].revised_text, "改边界后的手工稿");
  assert.ok(h.sync.hasManualText(1));
});

await check("改边界清旧自动台词，离页立即保存和补跑，先到的取消终态不被迟到响应覆盖", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  const save = deferred(), start = deferred();
  h.routes.set(reviewPost, () => save.promise);
  h.routes.set(endpoint, () => start.promise);
  const event = boundarySttForFirstSegment(h);
  Object.assign(h.state.reviews[1], {
    boundary_adjust: { left_delta: .2, right_delta: 0 }, revised_text: "原边界识别稿", boundary_stt_auto: true,
  });
  h.deck.callbacks.onBoundaryChange(.1, 0);
  assert.equal(h.state.reviews[1].revised_text, undefined);
  h.onDeactivate();
  await tick();
  const sent = h.requests(reviewPost)[0].reviews[1];
  assert.deepEqual(sent.boundary_adjust, { left_delta: .1, right_delta: 0 });
  assert.equal(sent.boundary_stt_auto, undefined);
  assert.equal(sent.revised_text, undefined);
  assert.deepEqual(h.requests(endpoint), []);
  save.resolve({ review_revision: 1 });
  await tick();
  assert.deepEqual(h.requests(endpoint), [{ scope: "current", ordinal: 1, auto: true }]);
  const seg = h.state.detail.segments[0];
  h.ctx.bus.emit("segment_stt", { ...event, status: "running" });
  assert.equal(seg.stt_pending, true);
  h.ctx.bus.emit("segment_stt", { ...event, status: "cancelled", review_revision: 2 });
  assert.equal(seg.stt_pending, false);
  start.resolve({ started: true, queued: 1, ordinals: [1] });
  await tick();
  assert.equal(seg.stt_pending, false);
  assert.equal(h.state.reviewRevision, 1);
  assert.equal(h.stt.activePendingCount, 0);
  assert.equal(h.stt.startingCount, 0);
});

await check("P2-35/36 补跑 STT 精确区分未归属与同名人物，空角色清除原有选择", async () => {
  const h = review();
  const endpoint = "POST /api/batches/A/stt";
  h.routes.set(endpoint, () => ({ started: true, queued: 0, ordinals: [] }));
  await h.triggerBatchStt("missing_target");
  const { segments, speakers } = h.state.detail;
  speakers.push({ speaker_label: "__remaining__" });
  Object.assign(segments[0], { speaker_label: "", view: "remaining", text: "" });
  Object.assign(segments[1], { speaker_label: "__remaining__", text: "" });
  Object.assign(segments[2], { speaker_label: "", speaker_kind: "remaining", text: "" });
  segments.push({ ...segments[0], ordinal: 4, filename: "4.wav", relative: "4.wav", path: "A/4.wav", stt_pending: true });
  const choose = (spkMode, spk = "") => {
    const target = new Control("button");
    Object.assign(target.dataset, { spk, spkMode });
    return h.$("rev-speaker-capsules").fire("click", { target });
  };
  await choose("unassigned");
  assert.deepEqual(h.state.filteredIndices, [0, 2, 3]);
  await h.$("rev-run-stt-btn").fire("click", { altKey: true });
  await tick();
  await choose("speaker", "__remaining__");
  assert.deepEqual(h.state.filteredIndices, [1]);
  assert.equal(h.$("exp-speaker").value, "__remaining__");
  await h.triggerBatchStt("missing_target");
  assert.deepEqual(h.requests(endpoint), [
    { scope: "missing_target", speaker: "Alice" },
    { scope: "missing_unassigned", speaker_label_filter: "__remaining__", ordinals: [1, 3] },
    { scope: "missing_target", speaker: "__remaining__" },
  ]);
  await h.deck.load({ path: "A/1.wav", durationHint: 3 });
  await choose("speaker", "Empty");
  assert.equal(h.state.activeSpeaker, "Empty");
  assert.deepEqual(h.state.filteredIndices, []);
  assert.equal(h.state.currentSegIndex, -1);
  assert.equal(h.deck.path, "");
});

await check("恢复推荐先等标注落盘，按两次保存返回的自动推荐更新当前人物选种", async () => {
  const h = review();
  const { segments } = h.state.detail;
  Object.assign(segments[1], { seed_auto: false, is_seed: false });
  segments.push({ ...segments[0], ordinal: 4, filename: "4.wav", relative: "4.wav", path: "A/4.wav",
    speaker_label: "Empty", is_seed: false });
  h._applyBatchDetail({ ...h.state.detail, seed_overrides: { 2: false, 4: false }, review_revision: 4 },
    { keepSpeaker: true, keepOrdinal: 1 });
  const save = deferred(), reset = deferred();
  const seeds = "POST /api/batches/A/seeds";
  h.routes.set(reviewPost, () => save.promise);
  h.routes.set(seeds, () => reset.promise);
  await h.applyDecision("wrong");
  await h.$("spk-seeds-btn").fire("click");
  const pending = h.$("seed-reset-auto-btn").fire("click");
  await tick();
  assert.equal(h.requests(reviewPost)[0].reviews[1].label, "wrong");
  assert.deepEqual(h.requests(seeds), []);
  assert.deepEqual(h.state.seedOverrides, { 2: false, 4: false });

  save.resolve({ review_revision: 5, auto_seed_ordinals: [2, 4] });
  await tick();
  assert.deepEqual(h.requests(seeds), [{ seed_overrides: { 1: null, 2: null, 3: null } }]);
  assert.deepEqual(segments.map((s) => s.seed_auto), [false, true, false, true]);
  assert.deepEqual(segments.map((s) => s.is_seed), [false, true, false, false]);
  reset.resolve({ seed_revision: 6, review_revision: 6, auto_seed_ordinals: [2, 3, 4] });
  await pending;
  assert.equal(h.state.reviewRevision, 5);
  assert.deepEqual(h.state.seedOverrides, { 4: false });
  assert.deepEqual(segments.map((s) => s.seed_auto), [false, true, true, true]);
  assert.deepEqual(segments.map((s) => s.is_seed), [false, true, true, false]);
});

await check("错人和重叠立即退出自动选种，直接导出排除该句，Ctrl+Z 恢复推荐", async () => {
  const h = reviewWithShortcuts();
  const endpoint = "POST /api/batches/A/speakers/export-seeds";
  h.routes.set(endpoint, () => ({ count: 2 }));
  const seg = h.state.detail.segments[0];
  for (const [index, label] of ["wrong", "overlap"].entries()) {
    await h.applyDecision(label);
    assert.equal(seg.is_seed, false);
    assert.equal(seg.seed_auto, false);
    await h.exportSelectedSeeds();
    assert.deepEqual(h.requests(endpoint)[index].ordinals, [2, 3]);
    h.keydown({ key: "z", ctrlKey: true, preventDefault() {} });
    await tick();
    assert.equal(h.state.reviews[1], undefined);
    assert.equal(seg.is_seed, true);
    assert.equal(seg.seed_auto, true);
  }
});

await check("P2-37/38/P2-4 取消选种绑定原音频且只前进一条，导出等待草稿和选种落盘", async () => {
  const h = review();
  const seed = deferred();
  h.routes.set("POST /api/batches/A/seeds", () => seed.promise);
  h.state.detail.segments[0].relative = "Alice\\001_ep\\audio\\1.wav";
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
  assert.deepEqual(h.requests("POST /api/batches/A/seeds"), [
    { seed_overrides: { 1: false }, audio_file: "Alice/001_ep/audio/1.wav" },
  ]);
  assert.equal(h.requests(reviewPost)[0].reviews[2].revised_text, "更新第二句");
  assert.deepEqual(h.requests(endpoint), []);
  save.reject(new Error("写入失败"));
  await pending;
  assert.deepEqual(h.requests(endpoint), []);
  h.routes.set(reviewPost, () => ({}));
  const retry = h.exportSelectedSeeds();
  await tick();
  assert.equal(h.requests(reviewPost).length, 2);
  assert.deepEqual(h.requests(endpoint), []);
  seed.resolve({ seed_revision: 5, review_revision: 5 });
  await retry;
  assert.equal(h.state.reviewRevision, null);
  assert.deepEqual(h.requests(endpoint), [
    { speaker_label: "Alice", speaker_name: "Alice", ordinals: [2, 3] },
  ]);
  h.state.detail.segments[0].relative = "Bob/001_ep/audio/1.wav";
  assert.equal(h.state.undoStack.at(-1).kind, "review");
  await h.undoLast();
  await h.undoLast();
  assert.equal(h.requests("POST /api/batches/A/seeds").length, 1);
  assert.equal(h.state.detail.segments[0].is_seed, false);
  assert.ok(h.messages.some((m) => m.level === "warn" && m.message.includes("选种撤销")));
});

await check("P2-5 选种队列首笔失败、末笔成功，仍拦截导出和切分", async () => {
  const seeds = "POST /api/batches/A/seeds";
  // 同一轮的等待者共享失败结果，各入口独立经历同一组并发操作。
  for (const [action, endpoint] of [
    ["flushSeedSaves", null],
    ["exportSelectedSeeds", "POST /api/batches/A/speakers/export-seeds"],
    ["splitCurrentSegment", "POST /api/batches/A/segments/split"],
  ]) {
    const h = review();
    const first = deferred();
    h.routes.set(seeds, ({ seed_overrides }) => seed_overrides[1] ? {} : first.promise);
    h.$("rev-autonext-chk").checked = false;
    h.setCurrentSeed(false);
    h.setCurrentSeed(true);
    Object.assign(h.deck, { duration: 3, _playheadSec: 1 });
    const pending = endpoint ? h[action]() : Promise.all([h.flushSeedSaves(), h.flushSeedSaves()]);
    await tick();
    assert.equal(h.requests(seeds).length, 1);
    first.reject(new Error("首笔选种写入失败"));
    const result = await pending;
    assert.equal(await h.state.seedSaveChain, true);
    assert.deepEqual(h.requests(seeds).map((body) => body.seed_overrides[1]), [false, true]);
    if (endpoint) {
      assert.deepEqual(h.requests(endpoint), []);
      assert.ok(h.messages.some((m) => m.level === "error" && /选种.*已取消/.test(m.message)), action);
    } else {
      assert.deepEqual(result, [false, false]);
    }
    assert.equal(await h.flushSeedSaves(), true);
  }
});

function settingsWithPendingWrites(initial = {}) {
  const h = harness();
  const writes = [];
  Object.assign(h.ctx.store.settings, initial);
  h.ctx.updateSettings = async (patch) => {
    const reply = deferred();
    writes.push({ patch, resolve: reply.resolve });
    await reply.promise;
    Object.assign(h.ctx.store.settings, patch);
    h.ctx.bus.emit("settings:change", h.ctx.store.settings);
  };
  initSettingsView(h.root, h.ctx);
  return { ...h, writes };
}

await check("P2-40/28/P2-11 刷新和保存回包保留新草稿，采样率提示随设置更新", async () => {
  const h = settingsWithPendingWrites();
  assert.match(h.root.innerHTML, /id="set-sr-48k-hint"[^>]*>[^<]*44\.1\s*kHz[^<]*48000[^<]*重采样/i);
  const hint = h.$("set-sr-48k-hint");
  assert.ok(hint.classList.contains("is-hidden"));
  const drafts = {
    "asr-model-path": "草稿-asr-model-path", "asr-api-base-url": "https://asr.invalid/v1",
    "asr-api-model": "草稿-asr-api-model", "llm-base-url": "https://chat.invalid/v1",
    "llm-model": "草稿-llm-model", "llm-api-key": "draft-chat-key",
  };
  for (const [key, value] of Object.entries(drafts)) {
    const input = h.$("set-" + key);
    input.value = value;
    await input.fire("input");
  }
  document.activeElement = null;
  Object.assign(h.ctx.store.settings, { export_sample_rate: 48000, llm_model: "server" });
  h.ctx.bus.emit("bootstrap:updated", h.ctx.store.bootstrap);
  assert.equal(h.$("set-sr").value, "48000");
  assert.equal(hint.classList.contains("is-hidden"), false);
  for (const [key, value] of Object.entries(drafts)) assert.equal(h.$("set-" + key).value, value);
  const save = h.$("set-llm-save");
  const pending = save.fire("click");
  await tick();
  assert.equal(save.disabled, true);
  assert.equal(h.writes[0].patch.llm_model, "草稿-llm-model");
  assert.equal(h.writes[0].patch.llm_api_key, drafts["llm-api-key"]);
  const model = h.$("set-llm-model"), key = h.$("set-llm-api-key");
  model.value = "保存期间的新模型";
  await model.fire("input");
  key.value = "未提交的新值";
  await key.fire("input");
  h.writes[0].resolve();
  await pending;
  assert.equal(h.ctx.store.settings.llm_model, "草稿-llm-model");
  h.ctx.bus.emit("bootstrap:updated", h.ctx.store.bootstrap);
  assert.equal(model.value, "保存期间的新模型");
  assert.equal(key.value, "未提交的新值");
  assert.equal(save.disabled, false);
});

function settingsWithSavedApis() {
  const h = harness();
  Object.assign(h.ctx.store.settings, {
    asr_api_base_url: "https://speech.invalid/v1", asr_api_model: "whisper", asr_api_key_set: true,
  });
  const writes = [];
  h.ctx.updateSettings = async (patch) => writes.push(patch);
  initSettingsView(h.root, h.ctx);
  return { ...h, writes };
}

await check("S5-v8-7 ASR 和 LLM 测试连接时清空地址或模型会就地提示，禁止回退测试旧配置", async () => {
  const h = settingsWithSavedApis();
  for (const [id, service] of [["asr-api", "asr"], ["llm", "llm"]]) {
    const endpoint = "POST /api/" + service + "/test";
    h.routes.set(endpoint, () => ({ ok: true }));
    const button = h.$("set-" + id + "-test");
    const status = h.$("set-" + id + "-test-status");
    for (const [field, warning] of [["base-url", /填写.*接口地址/], ["model", /填写.*模型名称/]]) {
      const input = h.$("set-" + id + "-" + field);
      const saved = input.value;
      assert.ok(saved, service + " 未预填 " + field);
      input.value = field === "base-url" ? "" : "  ";
      await input.fire("input");
      const before = h.messages.length;
      await button.fire("click");
      assert.deepEqual(h.requests(endpoint), []);
      assert.equal(h.messages[before].level, "warn");
      assert.match(h.messages[before].message, warning);
      assert.equal(status.textContent, h.messages[before].message);
      assert.equal(document.activeElement, input);
      input.value = saved;
      await input.fire("input");
    }
  }
});

await check("更换 LLM 或 ASR 接口后留空密钥，保存与连接测试均在前端拦截，等价地址仍可测试", async () => {
  const h = settingsWithSavedApis();
  for (const [id, service, equivalent] of [
    ["llm", "llm", "https://offline.invalid/v1/chat/completions"],
    ["asr-api", "asr", "https://speech.invalid/v1/audio/transcriptions"],
  ]) {
    const url = h.$("set-" + id + "-base-url");
    const key = h.$("set-" + service + "-api-key");
    const status = h.$("set-" + id + "-test-status");
    const endpoint = "POST /api/" + service + "/test";
    h.routes.set(endpoint, () => ({ ok: true }));
    assert.equal(key.value, "");
    url.value = "https://new.invalid/v1";
    await url.fire("input");
    assert.match(key.placeholder, /重新填写.*API Key/);
    assert.match(status.textContent, /地址已更改.*API Key/);
    for (const action of ["save", "test"]) {
      key.blur();
      const before = h.messages.length;
      await h.$("set-" + id + "-" + action).fire("click");
      assert.equal(document.activeElement, key);
      assert.equal(h.messages[before].level, "warn");
      assert.match(h.messages[before].message, /重新填写.*API Key/);
      assert.deepEqual(h.writes, []);
      assert.deepEqual(h.requests(endpoint), []);
    }
    key.blur();
    url.value = equivalent;
    await url.fire("input");
    assert.equal(status.textContent, "");
    await h.$("set-" + id + "-test").fire("click");
    assert.deepEqual(h.requests(endpoint), [{ base_url: equivalent, model: h.$("set-" + id + "-model").value }]);
  }
});

await check("修改连接参数使旧测试结果失效，旧回包也不能解除新请求的按钮锁", async () => {
  const h = settingsWithSavedApis();
  for (const [id, path] of [["asr-api", "asr"], ["llm", "llm"]]) {
    const first = deferred(), second = deferred();
    const replies = [first, second];
    h.routes.set("POST /api/" + path + "/test", () => replies.shift().promise);
    const button = h.$("set-" + id + "-test"), status = h.$("set-" + id + "-test-status");
    const model = h.$("set-" + id + "-model");
    const old = button.fire("click");
    assert.equal(button.disabled, true);
    model.value = "new-model";
    await model.fire("input");
    assert.equal(button.disabled, false);
    assert.equal(status.textContent, "");
    const current = button.fire("click");
    first.resolve({ ok: true, model: "old-model" });
    await old;
    assert.equal(button.disabled, true);
    assert.match(status.textContent, /正在测试/);
    second.resolve({ ok: true, model: model.value });
    await current;
    assert.equal(button.disabled, false);
    assert.match(status.textContent, /new-model/);
  }
  assert.equal(h.messages.filter((m) => m.level === "success").length, 2);
});

await check("P2-7 自定义 ASR 路径在写入 B 期间改回 A，失焦后按顺序持久化", async () => {
  const a = "C:/models/A", b = "C:/models/B";
  const h = settingsWithPendingWrites({ asr_model_path: a });
  const input = h.$("set-asr-model-path");
  const submitted = () => h.writes.map(({ patch }) => patch.asr_model_path);
  assert.equal(input.value, a);
  input.value = b;
  await input.fire("input");
  const savingB = input.fire("change");
  await tick();
  assert.deepEqual(submitted(), [b]);
  input.value = a;
  await input.fire("input");
  input.blur();
  const savingA = input.fire("blur");
  await tick();
  assert.deepEqual(submitted(), [b]);
  h.writes[0].resolve();
  await savingB;
  await tick();
  assert.deepEqual(submitted(), [b, a]);
  assert.equal(h.ctx.store.settings.asr_model_path, b);
  assert.equal(input.value, a);
  h.writes[1].resolve();
  await savingA;
  assert.equal(h.ctx.store.settings.asr_model_path, a);
  assert.equal(input.value, a);
});

await check("P2-5 合批排除待重整批次，入口和选择路径后都需确认标注已保存", async () => {
  const h = review();
  const fail = () => { throw new Error("标注写入失败"); };
  await h.edit("打开合批前的草稿");
  h.routes.set(reviewPost, fail);
  await h.openCorpusMergeModal();
  assert.equal(h.requests(reviewPost).length, 1);
  assert.deepEqual(h.requests("GET /api/batches"), []);
  assert.equal(h.ctx.modal.handle, undefined);

  h.routes.set(reviewPost, () => ({}));
  h.routes.set("GET /api/batches", () => [
    { name: "A", accepted_count: 3 },
    { name: "B", regroup_pending: true, has_speaker_tree: true, speakers: [{ speaker_label: "Bob", accepted_count: 2 }] },
  ]);
  await h.openCorpusMergeModal();
  const { handle, options } = h.ctx.modal;
  assert.match(options.bodyHtml, /<input\b[^>]*data-batch="B"[^>]*data-speaker="Bob"[^>]*\bdisabled\b/);
  // 即使旧的选择仍在 DOM 中，提交前也要重新检查批次状态。
  const selected = { checked: true, dataset: { mergeKind: "speaker", batch: "B", speaker: "Bob" } };
  handle.body.querySelector("#cm-batch-list").querySelectorAll = (selector) =>
    selector === 'input[type="checkbox"]:checked' ? [selected] : [];
  const submit = options.footerButtons.find((btn) => btn.onClick);
  await submit.onClick(handle);
  assert.ok(h.messages.some((m) => m.level === "warn" && /待人物重整/.test(m.message)));
  assert.deepEqual(h.requests("POST /api/dialog/save-file"), []);
  selected.dataset = { mergeKind: "batch", batch: "A" };
  const chooser = deferred();
  h.routes.set("POST /api/dialog/save-file", () => chooser.promise);
  const submitting = submit.onClick(handle);
  await tick();
  assert.equal(h.requests("POST /api/dialog/save-file").length, 1);
  await h.edit("选路径期间的草稿");
  h.routes.set(reviewPost, fail);
  chooser.resolve("C:/out.zip");
  await submitting;
  assert.equal(h.requests(reviewPost)[2].reviews[1].revised_text, "选路径期间的草稿");
  assert.deepEqual(h.requests("POST /api/corpus/merge"), []);
  assert.equal(h.state.exportBusy, false);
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

await check("关闭桥接立即返回，等工作台刷盘后按令牌回报失败和重试结果", async () => {
  const h = review();
  const prev = app.store.controllers.review, webview = window.pywebview;
  const replies = [], first = deferred();
  try {
    app.store.controllers.review = h;
    window.pywebview = { api: { finish_close_flush: (token, ok) => replies.push([token, ok]) } };
    h.routes.set(reviewPost, () => first.promise);
    await h.edit("关闭前待保存");
    assert.equal(window.__veStartCloseFlush("first"), true);
    await tick();
    assert.equal(h.requests(reviewPost)[0].reviews[1].revised_text, "关闭前待保存");
    assert.deepEqual(replies, []);
    first.reject(new Error("写入失败"));
    await tick();
    assert.deepEqual(replies, [["first", false]]);
    h.routes.set(reviewPost, () => ({ review_revision: 2 }));
    assert.equal(window.__veStartCloseFlush("retry"), true);
    await tick();
    assert.deepEqual(replies, [["first", false], ["retry", true]]);
    assert.equal(h.state.detail.reviews[1].revised_text, "关闭前待保存");
  } finally {
    app.store.controllers.review = prev;
    if (webview === undefined) delete window.pywebview;
    else window.pywebview = webview;
  }
});

await check("应用设置串行提交，前一笔失败后仍持久化后一笔并同步最新值", async () => {
  const h = harness();
  const endpoint = "POST /api/settings";
  const first = deferred(), second = deferred();
  const replies = [first, second];
  h.routes.set(endpoint, () => replies.shift().promise);
  const post = app.api.post, settings = app.store.settings;
  try {
    app.api.post = h.ctx.api.post;
    const failed = assert.rejects(app.updateSettings({ llm_model: "B" }, { silent: true }), /写入失败/);
    const saved = app.updateSettings({ llm_model: "C" }, { silent: true });
    await tick();
    assert.deepEqual(h.requests(endpoint), [{ llm_model: "B" }]);
    first.reject(new Error("写入失败"));
    await failed;
    await tick();
    assert.deepEqual(h.requests(endpoint), [{ llm_model: "B" }, { llm_model: "C" }]);
    second.resolve({ llm_model: "C" });
    assert.equal((await saved).llm_model, "C");
    assert.equal(app.store.settings.llm_model, "C");
  } finally {
    app.api.post = post;
    app.store.settings = settings;
  }
});

await check("Batch 2D #9 标注 409 冲突最多尝试 5 次（首次 + 4 次退避合并），切批时中止退避重试", async () => {
  const h = review();
  const delays = [];
  h.ctx.sleep = (ms) => {
    delays.push(ms);
    return Promise.resolve();
  };
  h._applyBatchDetail({ ...h.state.detail, review_revision: 1 }, { keepSpeaker: true, keepOrdinal: 1 });
  await h.edit("连续冲突本地稿");

  let serverRev = 1;
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    review_revision: serverRev,
    reviews: { 2: { ordinal: 2, filename: "2.wav", revised_text: "服务端版本" + serverRev } },
  }));
  h.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision < 5) {
      serverRev = base_revision + 1;
      throw Object.assign(new Error("标注版本冲突"), { status: 409, code: "review_conflict" });
    }
    return { review_revision: 6 };
  });

  assert.deepEqual(await h.$("exp-save-review-btn").fire("click"), [true]);
  assert.deepEqual(delays, [60, 120, 220, 350]);
  assert.deepEqual(h.requests(reviewPost).map((p) => p.base_revision), [1, 2, 3, 4, 5]);
  assert.equal(h.requests("GET /api/batches/A").length, 4);
  assert.equal(h.requests(reviewPost)[4].reviews[1].revised_text, "连续冲突本地稿");
  assert.equal(h.requests(reviewPost)[4].reviews[2].revised_text, "服务端版本5");
  assert.equal(h.state.reviewRevision, 6);
  assert.equal(h.sync.dirtyOrdCount, 0);

  // 连续 5 次均冲突时在第 5 次后报错并保留本地脏数据。
  delays.length = 0;
  await h.edit("全部冲突保留稿");
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    review_revision: ++serverRev,
  }));
  h.routes.set(reviewPost, () => {
    throw Object.assign(new Error("标注版本冲突"), { status: 409, code: "review_conflict" });
  });
  assert.deepEqual(await h.$("exp-save-review-btn").fire("click"), [false]);
  assert.deepEqual(delays, [60, 120, 220, 350]);
  assert.equal(h.requests(reviewPost).length, 10);
  assert.equal(h.requests("GET /api/batches/A").length, 8);
  assert.equal(h.$("rev-save-status").textContent, "保存冲突");
  assert.ok(h.messages.some((m) => m.level === "error" && /标注保存冲突/.test(m.message)));
  assert.equal(h.state.reviews[1].revised_text, "全部冲突保留稿");
  assert.equal(h.sync.isOrdDirty(1), true);

  // 退避等待期间切换批次，唤醒后不再拉取旧批次详情或继续提交。
  const wait = deferred();
  const msgCountBefore = h.messages.length;
  h.ctx.sleep = (ms) => {
    delays.push(ms);
    return wait.promise;
  };
  const saving = h.sync.saveNow(true);
  await tick();
  assert.equal(h.requests(reviewPost).length, 11);
  assert.equal(h.requests("GET /api/batches/A").length, 8);
  h.state.currentBatch = "B";
  wait.resolve();
  assert.equal(await saving, false);
  assert.equal(h.requests("GET /api/batches/A").length, 8);
  assert.equal(h.requests(reviewPost).length, 11);
  assert.equal(h.messages.length, msgCountBefore);
});

await check("Batch 2D #12 媒体、波形、背景与 SSE URL 不再拼接明文 ?token=，API 仍携带 X-VE-Token", async () => {
  const prevLocation = window.location;
  const prevHistory = window.history;
  const prevEventSource = globalThis.EventSource;
  const prevFetch = globalThis.fetch;
  const prevCloseFlush = window.__veStartCloseFlush;
  const prevCtxListeners = new Set(window.listeners.get("contextmenu"));
  const prevKeyListeners = new Set(window.listeners.get("keydown"));
  const replaced = [];
  const sseUrls = [];
  const fetches = [];
  let tokenApp = null;
  try {
    window.location = { search: "?token=ve-secret-token&view=review", pathname: "/studio", hash: "#top" };
    window.history = { replaceState: (_state, _title, url) => replaced.push(url) };
    const appSource = rewriteImports(
      "app.js",
      sources.get("app.js").replace("\nboot();", "\nexport { EventBus };"),
      new Map()
    );
    tokenApp = await import(
      "data:text/javascript;base64," + Buffer.from(appSource + "\n// token-url-audit\n").toString("base64")
    );
    assert.equal(tokenApp.getAuthToken(), "ve-secret-token");
    assert.deepEqual(replaced, ["/studio?view=review#top"]);

    const urls = [
      tokenApp.mediaUrl("A/1.wav"),
      tokenApp.mediaSliceUrl("A/stem.wav", 1.25, 3.5),
      tokenApp.videoSliceUrl("A/1.mp4", 1.25, 3.5),
      tokenApp.waveformUrl("A/1.wav", 520, 0.5, 2.5),
      tokenApp.backgroundUrl(7),
    ];
    for (const url of urls) {
      assert.doesNotMatch(url, /(?:^|[?&])token=/i, url);
      assert.ok(!url.includes("ve-secret-token"), url);
    }
    assert.equal(tokenApp.backgroundUrl(7), "/api/background?v=7");

    globalThis.EventSource = class extends Control {
      constructor(url) {
        super("es");
        sseUrls.push(url);
      }
      close() {}
    };
    new tokenApp.EventBus().connect();
    assert.deepEqual(sseUrls, ["/api/events"]);

    globalThis.fetch = async (path, init) => {
      fetches.push({ path, init });
      if (path === "/api/settings") {
        return { ok: true, status: 200, json: async () => ({ ok: true, data: { ok: 1 } }) };
      }
      if (path === "/api/media?path=A%2F2.wav") {
        return { ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(8) };
      }
      if (path === "/api/media?path=missing.wav") {
        return { ok: false, status: 404 };
      }
      throw new Error("network aborted");
    };
    const settings = await tokenApp.api.get("/api/settings");
    assert.deepEqual(settings, { ok: 1 });
    assert.equal(fetches[0].init.headers["X-VE-Token"], "ve-secret-token");
    assert.equal(fetches[0].init.credentials, "same-origin");

    const ac = new AbortController();
    assert.equal(await tokenApp.prefetchMedia("/api/media?path=A%2F2.wav", { signal: ac.signal }), true);
    assert.equal(fetches[1].init.method, "GET");
    assert.equal(fetches[1].init.credentials, "same-origin");
    assert.equal(fetches[1].init.priority, "low");
    assert.equal(fetches[1].init.signal, ac.signal);
    assert.equal(await tokenApp.prefetchMedia("/api/media?path=missing.wav"), false);
    assert.equal(await tokenApp.prefetchMedia("/api/media?path=broken.wav"), false);
  } finally {
    tokenApp?.clearPrefetchedMediaCache?.();
    window.location = prevLocation;
    if (prevHistory === undefined) delete window.history;
    else window.history = prevHistory;
    if (prevEventSource === undefined) delete globalThis.EventSource;
    else globalThis.EventSource = prevEventSource;
    globalThis.fetch = prevFetch;
    window.__veStartCloseFlush = prevCloseFlush;
    for (const fn of [...(window.listeners.get("contextmenu") || [])]) {
      if (!prevCtxListeners.has(fn)) window.removeEventListener("contextmenu", fn);
    }
    for (const fn of [...(window.listeners.get("keydown") || [])]) {
      if (!prevKeyListeners.has(fn)) window.removeEventListener("keydown", fn);
    }
  }
});

await check("Batch 2D #13 更新弹窗提供校验并修复程序文件入口，支持无损提示与损坏一键修复", async () => {
  const h = harness();
  const baseModal = modalHost();
  const origOpen = baseModal.open.bind(baseModal);
  baseModal.open = (options) => {
    const handle = origOpen(options);
    handle.body = new ReviewMarkup("div");
    handle.body.innerHTML = options.bodyHtml || "";
    handle.footer = new ReviewMarkup("div");
    return handle;
  };
  h.ctx.modal = baseModal;
  const getPaths = [];
  const baseInfo = {
    has_update: false,
    has_code_update: false,
    is_newer_version: false,
    current_version: "1.4.1",
    current_build: 141,
    remote_version: "1.4.1",
    remote_build: 141,
    runtime_migration: null,
  };
  let nextReply = () => ({ ...baseInfo });
  h.routes.set("GET /api/updates/check", (_body, path) => {
    getPaths.push(path);
    return nextReply(path);
  });
  h.routes.set("POST /api/updates/apply", () => ({ started: true }));

  // Case 1：普通检查已是最新 -> 底部包含「校验并修复程序文件」和「重新检查」
  await openUpdaterModal(h.ctx);
  const { handle } = h.ctx.modal;
  assert.deepEqual(getPaths, ["/api/updates/check"]);
  assert.equal(handle.body.querySelector(".updater-uptodate-title").textContent, "当前已是最新版本");
  const findFooterBtn = (id) => handle.footer.children.find((btn) => btn.id === id);
  const repairBtn1 = findFooterBtn("upd-repair-btn");
  const recheckBtn1 = findFooterBtn("upd-recheck-btn");
  assert.equal(repairBtn1?.textContent, "校验并修复程序文件");
  assert.equal(recheckBtn1?.textContent, "重新检查");

  // 点击校验修复 -> 展示完整性校验加载文案，无差异时提示程序文件完整无损
  const intactDeferred = deferred();
  nextReply = () => intactDeferred.promise;
  const checkingIntact = repairBtn1.fire("click");
  assert.equal(handle.body.querySelector(".updater-loading-text").textContent, "正在校验本地程序文件完整性…");
  intactDeferred.resolve({ ...baseInfo });
  await checkingIntact;
  assert.equal(getPaths.at(-1), "/api/updates/check?repair=1");
  assert.equal(
    handle.body.querySelector(".updater-uptodate-title").textContent,
    "程序文件完整无损（所有受管文件校验通过）"
  );

  // Case 2：代码最新但显卡驱动告警阻断运行库升级 -> 同样保留校验并修复按钮且无损提示清晰
  const driverWarnInfo = {
    ...baseInfo,
    runtime_migration: {
      from_profile: "cu118",
      to_profile: "cu128",
      driver_warning: "请先升级 NVIDIA 驱动至 570 以上",
    },
  };
  nextReply = () => driverWarnInfo;
  await findFooterBtn("upd-recheck-btn").fire("click");
  assert.equal(handle.body.querySelector(".updater-uptodate-title").textContent, "程序代码已是最新版本");
  const repairBtn2 = findFooterBtn("upd-repair-btn");
  assert.equal(repairBtn2?.textContent, "校验并修复程序文件");
  await repairBtn2.fire("click");
  assert.equal(getPaths.at(-1), "/api/updates/check?repair=1");
  assert.equal(
    handle.body.querySelector(".updater-uptodate-title").textContent,
    "程序文件完整无损（所有受管文件校验通过）"
  );

  // Case 4：repair=1 检测到损坏/缺失文件 -> 复用更新详情与一键应用修复流程
  nextReply = () => ({
    ...baseInfo,
    has_update: true,
    has_code_update: true,
    is_newer_version: false,
    download_size: "18.2 KB",
    changed_files: [{ path: "launcher/web/app.js", action: "repair" }],
    removed_files: [],
    changelog: [],
  });
  await findFooterBtn("upd-repair-btn").fire("click");
  assert.equal(getPaths.at(-1), "/api/updates/check?repair=1");
  assert.equal(
    handle.body.querySelector(".updater-header-title").textContent,
    "检测到缺失或损坏的程序文件，可一键修复"
  );
  assert.ok(handle.body.innerHTML.includes("launcher/web/app.js"));
  const applyRestartBtn = handle.footer.children.at(-1);
  await applyRestartBtn.fire("click");
  assert.deepEqual(h.requests("POST /api/updates/apply"), [
    { relaunch: true, apply_runtime_migration: false, allow_repair: true },
  ]);
  handle.close();
});

await check("Batch 2 审查修复 P1-3/P2-2/P2-3：更新弹窗透传 allow_repair、运行库分支保留修复入口、未校验不误报无损", async () => {
  const makeUpdaterHarness = () => {
    const h = harness();
    const baseModal = modalHost();
    const origOpen = baseModal.open.bind(baseModal);
    baseModal.open = (options) => {
      const handle = origOpen(options);
      handle.body = new ReviewMarkup("div");
      handle.body.innerHTML = options.bodyHtml || "";
      handle.footer = new ReviewMarkup("div");
      return handle;
    };
    h.ctx.modal = baseModal;
    return h;
  };

  const h = makeUpdaterHarness();
  const getPaths = [];
  const baseInfo = {
    has_update: false,
    has_code_update: false,
    is_newer_version: false,
    current_version: "1.4.2",
    current_build: 142,
    remote_version: "1.4.1",
    remote_build: 141,
    runtime_migration: null,
  };
  let nextCheckReply = () => ({ ...baseInfo, repair_mode: false, repair_verified: false });
  let nextApplyReply = () => ({ started: true });
  h.routes.set("GET /api/updates/check", (_body, path) => {
    getPaths.push(path);
    return nextCheckReply(path);
  });
  h.routes.set("POST /api/updates/apply", (body) => nextApplyReply(body));

  // P2-3：普通检查返回 repair_mode: false, repair_verified: false 时，仍正常显示已是最新版本
  await openUpdaterModal(h.ctx);
  const { handle } = h.ctx.modal;
  const findFooterBtn = (id) => handle.footer.children.find((btn) => btn.id === id);
  assert.equal(handle.body.querySelector(".updater-uptodate-title").textContent, "当前已是最新版本");

  // P2-3 Case 1：repair=1 返回 repair_verified: false -> 提示未执行校验，绝不误报完整无损
  nextCheckReply = () => ({ ...baseInfo, repair_mode: true, repair_verified: false });
  await findFooterBtn("upd-repair-btn").fire("click");
  assert.equal(getPaths.at(-1), "/api/updates/check?repair=1");
  const unverifiedTitle1 = handle.body.querySelector(".updater-uptodate-title").textContent;
  assert.equal(unverifiedTitle1, "未执行文件完整性校验（远端清单版本低于当前本地版本）");
  assert.doesNotMatch(unverifiedTitle1, /完整无损|校验通过/);
  const unverifiedBadge1 = handle.body.querySelector(".updater-uptodate-card").querySelector(".pill-amber");
  assert.equal(unverifiedBadge1?.textContent, "未校验");
  assert.equal(handle.body.querySelector(".updater-uptodate-card").querySelector(".pill-success"), null);

  // P2-3 Case 2：驱动告警阻断运行库升级 + repair_verified: false -> 同样不误报完整无损
  nextCheckReply = () => ({
    ...baseInfo,
    repair_mode: true,
    repair_verified: false,
    runtime_migration: {
      from_profile: "cu118",
      to_profile: "cu128",
      driver_warning: "请先升级 NVIDIA 驱动",
    },
  });
  await findFooterBtn("upd-repair-btn").fire("click");
  assert.equal(
    handle.body.querySelector(".updater-uptodate-title").textContent,
    "未执行文件完整性校验（远端清单版本低于当前本地版本）"
  );

  // P2-2 & P2-3 Case 3（纯运行库升级分支）：存在 #upd-repair-btn，升级中禁用、失败后恢复，并可触发 ?repair=1
  const runtimeOnlyInfo = {
    ...baseInfo,
    has_update: true,
    has_code_update: false,
    repair_mode: false,
    repair_verified: false,
    runtime_migration: {
      from_profile: "cu118",
      to_profile: "cu128",
      archive_size: 3 * 1024 * 1024 * 1024,
    },
  };
  nextCheckReply = () => runtimeOnlyInfo;
  await findFooterBtn("upd-recheck-btn").fire("click");
  const case3RepairBtn = findFooterBtn("upd-repair-btn");
  assert.equal(case3RepairBtn?.textContent, "校验并修复程序文件");
  assert.equal(case3RepairBtn.disabled, false);

  // Case 3 运行库升级进行中禁用 #upd-repair-btn，SSE 报错后恢复
  const rtApplyBtn = handle.footer.children.at(-1);
  await rtApplyBtn.fire("click");
  assert.equal(case3RepairBtn.disabled, true);
  assert.deepEqual(h.requests("POST /api/updates/apply").at(-1), {
    relaunch: true,
    apply_runtime_migration: true,
    allow_repair: false,
  });
  h.ctx.bus.emit("update_progress", { status: "error", error: "运行库下载中断" });
  assert.equal(case3RepairBtn.disabled, false);

  // Case 3 点击 #upd-repair-btn 触发 ?repair=1；返回 repair_verified: false 不误报完整无损
  nextCheckReply = () => ({
    ...runtimeOnlyInfo,
    repair_mode: true,
    repair_verified: false,
  });
  await case3RepairBtn.fire("click");
  assert.equal(getPaths.at(-1), "/api/updates/check?repair=1");
  const case3UnverifiedTitle = handle.body.querySelector(".updater-header-title").textContent;
  assert.equal(
    case3UnverifiedTitle,
    "未执行文件完整性校验（远端清单版本低于当前本地版本），检测到可为当前显卡升级专用运行库"
  );
  assert.doesNotMatch(case3UnverifiedTitle, /完整无损|校验通过/);

  // Case 3 再次点 #upd-repair-btn 返回 repair_verified: true -> 正确显示校验通过
  nextCheckReply = () => ({
    ...runtimeOnlyInfo,
    remote_version: "1.4.2",
    remote_build: 142,
    repair_mode: true,
    repair_verified: true,
  });
  await findFooterBtn("upd-repair-btn").fire("click");
  assert.equal(
    handle.body.querySelector(".updater-header-title").textContent,
    "程序文件完整无损（所有受管文件校验通过），检测到可为当前显卡升级专用运行库"
  );

  // P1-3：修复模式检测到损坏文件 -> 首次应用、SSE 下载失败后重试、apply 接口异常后重试，均携带 allow_repair: true
  nextCheckReply = () => ({
    ...baseInfo,
    remote_version: "1.4.2",
    remote_build: 142,
    has_update: true,
    has_code_update: true,
    is_newer_version: false,
    repair_mode: true,
    repair_verified: true,
    download_size: "24.0 KB",
    changed_files: [{ path: "launcher/web/settings.js", action: "repair" }],
    removed_files: [],
    changelog: [],
  });
  await findFooterBtn("upd-repair-btn").fire("click");
  const repairNoRestartBtn = handle.footer.children.at(-2);
  const repairRestartBtn = handle.footer.children.at(-1);
  assert.equal(repairNoRestartBtn.textContent, "仅下载并修复");
  assert.equal(repairRestartBtn.textContent, "一键修复并重启");

  // 1) 首次点击应用修复
  await repairRestartBtn.fire("click");
  assert.deepEqual(h.requests("POST /api/updates/apply").at(-1), {
    relaunch: true,
    apply_runtime_migration: false,
    allow_repair: true,
  });

  // 2) 下载失败（SSE error）后再次点击重试（仅下载并修复）
  h.ctx.bus.emit("update_progress", { status: "error", error: "校验失败，请重试" });
  assert.equal(repairNoRestartBtn.disabled, false);
  assert.equal(repairRestartBtn.disabled, false);
  nextApplyReply = () => {
    throw new Error("临时网络错误");
  };
  await repairNoRestartBtn.fire("click");
  assert.deepEqual(h.requests("POST /api/updates/apply").at(-1), {
    relaunch: false,
    apply_runtime_migration: false,
    allow_repair: true,
  });

  // 3) apply 接口报错恢复后再次点击重试（一键修复并重启）
  nextApplyReply = () => ({ started: true });
  await repairRestartBtn.fire("click");
  assert.deepEqual(h.requests("POST /api/updates/apply").at(-1), {
    relaunch: true,
    apply_runtime_migration: false,
    allow_repair: true,
  });
  handle.close();

  // 普通新版本更新模式：POST /api/updates/apply 显式携带 allow_repair: false
  nextCheckReply = () => ({
    ...baseInfo,
    remote_version: "1.5.0",
    remote_build: 150,
    has_update: true,
    has_code_update: true,
    is_newer_version: true,
    repair_mode: false,
    repair_verified: false,
    download_size: "120 KB",
    changed_files: [{ path: "launcher/web/app.js", action: "modify" }],
    removed_files: [],
    changelog: ["修复更新流程"],
  });
  await openUpdaterModal(h.ctx);
  await h.ctx.modal.handle.footer.children.at(-1).fire("click");
  assert.deepEqual(h.requests("POST /api/updates/apply").at(-1), {
    relaunch: true,
    apply_runtime_migration: false,
    allow_repair: false,
  });
  h.ctx.modal.handle.close();
});

await check("Batch 2D #15 F2 快捷键直接编辑当前句台词，锁定/编辑中/无当前句/带修饰键时安全忽略", async () => {
  const h = reviewWithShortcuts();
  let prevented = false;
  h.keydown({ key: "F2", shiftKey: true, preventDefault: () => { prevented = true; } });
  h.keydown({ key: "F2", ctrlKey: true, preventDefault: () => { prevented = true; } });
  h.keydown({ key: "F2", altKey: true, preventDefault: () => { prevented = true; } });
  assert.equal(prevented, false);
  assert.equal(h.state.inlineEditOrd, null);

  // 正常按下 F2 立即进入当前句行内编辑
  h.keydown({ key: "F2", preventDefault: () => { prevented = true; } });
  assert.equal(prevented, true);
  const input = h.row(0).querySelector("input.seg-inline-edit");
  assert.ok(input, "按下 F2 未进入行内编辑");
  assert.equal(document.activeElement, input);
  assert.equal(input.value, "台词1");

  // 已处于文本编辑态时再次按 F2 不抢占输入事件
  let nestedPrevented = false;
  h.keydown({ key: "F2", target: input, preventDefault: () => { nestedPrevented = true; } });
  assert.equal(nestedPrevented, false);

  await h.typeText(input, "F2 校对台词");
  await h.viewport.fire("keydown", { target: input, key: "Enter" });
  assert.equal(h.preview(), "F2 校对台词");

  // 交互锁定时按 F2 阻止默认行为但不启动编辑
  h.state.batchSwitching = true;
  let lockedPrevented = false;
  h.keydown({ key: "F2", preventDefault: () => { lockedPrevented = true; } });
  assert.equal(lockedPrevented, true);
  assert.equal(h.state.inlineEditOrd, null);
  h.state.batchSwitching = false;

  // 无当前句时按 F2 安全忽略
  h.state.currentSegIndex = -1;
  let emptyPrevented = false;
  h.keydown({ key: "F2", preventDefault: () => { emptyPrevented = true; } });
  assert.equal(emptyPrevented, true);
  assert.equal(h.state.inlineEditOrd, null);
});

await check("Batch 2D #15 切句时轻量低优先级预取 N+1 音频，支持取消、去重、切批清理和静默容错", async () => {
  const h = review();
  const prefetches = [];
  h.ctx.prefetchMedia = (url, { signal } = {}) => {
    const req = deferred();
    prefetches.push({ url, signal, req });
    return req.promise;
  };

  // 选中第 0 句 -> 仅预取下一句（N+1，第 1 句）
  h.selectSegment(0, false);
  assert.equal(prefetches.length, 1);
  assert.equal(prefetches[0].url, app.mediaUrl("A/2.wav"));
  assert.equal(prefetches[0].signal.aborted, false);

  // 连续快切到第 1 句 -> 取消未完成的旧预取并开始预取第 2 句
  h.selectSegment(1, false);
  assert.equal(prefetches[0].signal.aborted, true);
  assert.equal(prefetches.length, 2);
  assert.equal(prefetches[1].url, app.mediaUrl("A/3.wav"));
  assert.equal(prefetches[1].signal.aborted, false);

  // 第 2 句预取完成后，回到第 0 句会重试此前被取消的第 1 句；第 1 句完成后再切到第 1 句命中去重缓存
  prefetches[1].req.resolve(true);
  await tick();
  h.selectSegment(0, false);
  assert.equal(prefetches.length, 3);
  assert.equal(prefetches[2].url, app.mediaUrl("A/2.wav"));
  prefetches[2].req.resolve(true);
  await tick();

  h.selectSegment(1, false);
  assert.equal(prefetches.length, 3);

  // 切到最后一句（无 N+1）不发新请求
  h.selectSegment(2, false);
  assert.equal(prefetches.length, 3);

  // 下一句带上下文窗口时预取对应的 /api/media-slice URL，且预取失败静默忽略绝不弹 toast
  h.state.detail.segments[1].context = {
    available: true,
    stem_path: "A/stem.wav",
    core_start: 10,
    core_end: 13,
    stem_duration: 30,
    default_pad: 0.8,
    max_pad: 30,
  };
  h.selectSegment(0, false);
  assert.equal(prefetches.length, 4);
  assert.equal(prefetches[3].url, app.mediaSliceUrl("A/stem.wav", 9.2, 13.8));
  prefetches[3].req.reject(new Error("local server busy"));
  await tick();
  assert.deepEqual(h.messages, []);

  // 再次发起未完成预取后切批 -> 中止旧批次预取并清空去重缓存
  h.selectSegment(0, false);
  assert.equal(prefetches.length, 5);
  assert.equal(prefetches[4].signal.aborted, false);
  h._applyBatchDetail({
    name: "B",
    speakers: [],
    segments: [
      { ordinal: 1, filename: "1.wav", path: "A/2.wav", duration: 3, text: "B1", row: {} },
      { ordinal: 2, filename: "2.wav", path: "A/3.wav", duration: 3, text: "B2", row: {} },
    ],
    reviews: {},
    manifest: {},
    seed_overrides: {},
  });
  assert.equal(prefetches[4].signal.aborted, true);
  assert.equal(prefetches.length, 6);
  assert.equal(prefetches[5].url, app.mediaUrl("A/3.wav"));

  // 离开复核页时取消进行中的预取
  h.onDeactivate();
  assert.equal(prefetches[5].signal.aborted, true);
});

await check("Batch 2 审查修复 P2-1：内存 Blob/ObjectURL 预取缓存复用、LRU 淘汰与活跃播放 URL 保护", async () => {
  const prevFetch = globalThis.fetch;
  const prevCreateObjectURL = URL.createObjectURL;
  const prevRevokeObjectURL = URL.revokeObjectURL;
  const flushMicrotasks = async () => {
    for (let i = 0; i < 6; i++) await tick();
  };

  let blobSeq = 0;
  const created = new Map();
  const revoked = [];
  const fetched = [];
  const sizeByUrl = new Map();
  const headerLenByUrl = new Map();
  const cancelledBodies = [];

  try {
    app.clearPrefetchedMediaCache();
    URL.createObjectURL = (blob) => {
      const objUrl = `blob:test-prefetch/${++blobSeq}`;
      created.set(objUrl, blob);
      return objUrl;
    };
    URL.revokeObjectURL = (objUrl) => {
      revoked.push(objUrl);
    };
    globalThis.fetch = async (url, init) => {
      fetched.push({ url, init });
      if (headerLenByUrl.has(url)) {
        const declared = headerLenByUrl.get(url);
        return {
          ok: true,
          status: 200,
          headers: { get: (k) => (k.toLowerCase() === "content-length" ? String(declared) : "audio/wav") },
          body: { cancel: async () => { cancelledBodies.push(url); } },
          blob: async () => assert.fail("超过单条上限的 Content-Length 不应继续读取 blob"),
        };
      }
      if (sizeByUrl.has(url)) {
        const size = sizeByUrl.get(url);
        return {
          ok: true,
          status: 200,
          headers: { get: () => null },
          blob: async () => ({ size }),
        };
      }
      return {
        ok: true,
        status: 200,
        headers: { get: (k) => (k.toLowerCase() === "content-type" ? "audio/wav" : null) },
        blob: async () => new Blob([new Uint8Array(64)], { type: "audio/wav" }),
      };
    };

    // 1) 基础缓存命中、重复预取不重发请求、单条超 12 MiB 跳过缓存
    const u1 = "/api/media?path=cache%2F1.wav";
    assert.equal(app.resolvePrefetchedMediaUrl(u1), u1);
    assert.equal(await app.prefetchMedia(u1), true);
    const obj1 = app.resolvePrefetchedMediaUrl(u1);
    assert.match(obj1, /^blob:test-prefetch\//);
    assert.equal(fetched.length, 1);
    assert.equal(await app.prefetchMedia(u1), true);
    assert.equal(fetched.length, 1);

    const bigHeaderUrl = "/api/media?path=cache%2Ftoo-big-header.wav";
    headerLenByUrl.set(bigHeaderUrl, 12 * 1024 * 1024 + 1);
    assert.equal(await app.prefetchMedia(bigHeaderUrl), false);
    assert.equal(app.resolvePrefetchedMediaUrl(bigHeaderUrl), bigHeaderUrl);
    assert.deepEqual(cancelledBodies, [bigHeaderUrl]);

    const bigBlobUrl = "/api/media?path=cache%2Ftoo-big-blob.wav";
    sizeByUrl.set(bigBlobUrl, 12 * 1024 * 1024 + 1);
    assert.equal(await app.prefetchMedia(bigBlobUrl), false);
    assert.equal(app.resolvePrefetchedMediaUrl(bigBlobUrl), bigBlobUrl);

    // 2) LRU 条数上限（6 条）：访问 u1 刷新热度后写入 u7，淘汰最久未用的 u2 并 revokeObjectURL
    const urls = [u1];
    const objUrls = [obj1];
    for (let i = 2; i <= 6; i++) {
      const u = `/api/media?path=cache%2F${i}.wav`;
      urls.push(u);
      assert.equal(await app.prefetchMedia(u), true);
      objUrls.push(app.resolvePrefetchedMediaUrl(u));
    }
    assert.equal(app.resolvePrefetchedMediaUrl(u1), obj1);
    const u7 = "/api/media?path=cache%2F7.wav";
    assert.equal(await app.prefetchMedia(u7), true);
    const obj7 = app.resolvePrefetchedMediaUrl(u7);
    assert.equal(app.resolvePrefetchedMediaUrl(urls[1]), urls[1]);
    assert.equal(app.resolvePrefetchedMediaUrl(u1), obj1);
    assert.equal(app.resolvePrefetchedMediaUrl(u7), obj7);
    assert.deepEqual(revoked, [objUrls[1]]);

    // 3) clearPrefetchedMediaCache 清空剩余 6 条并逐一 revokeObjectURL
    app.clearPrefetchedMediaCache();
    assert.equal(revoked.length, 7);
    for (const expectedObj of [obj1, ...objUrls.slice(2), obj7]) {
      assert.ok(revoked.includes(expectedObj), "未释放 ObjectURL: " + expectedObj);
    }
    assert.equal(app.resolvePrefetchedMediaUrl(u1), u1);
    assert.equal(app.resolvePrefetchedMediaUrl(u7), u7);

    // 4) LRU 总字节上限（24 MiB）：3 条 9 MiB 连续入缓存时自动淘汰最老的第 1 条
    revoked.length = 0;
    const b1 = "/api/media?path=bytes%2F1.wav";
    const b2 = "/api/media?path=bytes%2F2.wav";
    const b3 = "/api/media?path=bytes%2F3.wav";
    for (const u of [b1, b2, b3]) sizeByUrl.set(u, 9 * 1024 * 1024);
    assert.equal(await app.prefetchMedia(b1), true);
    const b1Obj = app.resolvePrefetchedMediaUrl(b1);
    assert.equal(await app.prefetchMedia(b2), true);
    const b2Obj = app.resolvePrefetchedMediaUrl(b2);
    assert.equal(await app.prefetchMedia(b3), true);
    const b3Obj = app.resolvePrefetchedMediaUrl(b3);
    assert.deepEqual(revoked, [b1Obj]);
    assert.equal(app.resolvePrefetchedMediaUrl(b1), b1);
    assert.equal(app.resolvePrefetchedMediaUrl(b2), b2Obj);
    assert.equal(app.resolvePrefetchedMediaUrl(b3), b3Obj);
    app.clearPrefetchedMediaCache();
    assert.deepEqual(revoked, [b1Obj, b2Obj, b3Obj]);

    // 5) review.js + WaveformDeck 联调：N+1 预取瞬时复用 blob URL、同逻辑 URL 不重复 load、活跃 URL 防提前 revoke
    revoked.length = 0;
    const h = review();
    h.ctx.prefetchMedia = app.prefetchMedia;
    let audioLoadCalls = 0;
    const origAudioLoad = h.deck.audio.load.bind(h.deck.audio);
    h.deck.audio.load = () => {
      audioLoadCalls += 1;
      return origAudioLoad();
    };

    h.selectSegment(0, false);
    await flushMicrotasks();
    const seg2LogicalUrl = app.mediaUrl("A/2.wav");
    const seg2BlobUrl = app.resolvePrefetchedMediaUrl(seg2LogicalUrl);
    assert.match(seg2BlobUrl, /^blob:test-prefetch\//);

    const loadsBeforeSeg2 = audioLoadCalls;
    h.selectSegment(1, false);
    await flushMicrotasks();
    assert.equal(h.deck.audio.src, seg2BlobUrl);
    assert.equal(audioLoadCalls, loadsBeforeSeg2 + 1);
    const seg3LogicalUrl = app.mediaUrl("A/3.wav");
    const seg3BlobUrl = app.resolvePrefetchedMediaUrl(seg3LogicalUrl);
    assert.match(seg3BlobUrl, /^blob:test-prefetch\//);

    // 同一逻辑 URL 再次 load（如更新边界/区间）不把 blob: URL 误判成不同资源重复 audio.load()
    await h.deck.load({ path: "A/2.wav", durationHint: 3, leftDelta: 0.1 });
    assert.equal(audioLoadCalls, loadsBeforeSeg2 + 1);
    assert.equal(h.deck.audio.src, seg2BlobUrl);

    // 离页触发清空缓存：未活跃的 seg3BlobUrl 立即 revoke，但正在播放持有的 seg2BlobUrl 受保护不提前 revoke
    h.onDeactivate();
    assert.ok(revoked.includes(seg3BlobUrl), "离页未释放非活跃预取 ObjectURL");
    assert.equal(revoked.includes(seg2BlobUrl), false, "不得提前撤销当前活跃播放的 ObjectURL");

    // 切到第 2 句（卸载旧活跃音频）后，受保护的 seg2BlobUrl 立即延迟释放
    h.selectSegment(2, false);
    await flushMicrotasks();
    assert.ok(revoked.includes(seg2BlobUrl), "切换音频后未释放已淘汰的旧活跃 ObjectURL");

    // 6) 结构性切句（split）与撤销（undo）自动清空预取缓存，防旧切句音频残留
    revoked.length = 0;
    h.selectSegment(0, false);
    await flushMicrotasks();
    const preSplitBlobUrl = app.resolvePrefetchedMediaUrl(app.mediaUrl("A/2.wav"));
    assert.match(preSplitBlobUrl, /^blob:test-prefetch\//);

    const [seg0, ...restSegs] = h.state.detail.segments;
    const splitLeft = { ...seg0, duration: 1.5 };
    const splitRight = { ...seg0, ordinal: 4, filename: "4.wav", relative: "4.wav", path: "A/4.wav", duration: 1.5, row: {} };
    const splitDetail = { ...h.state.detail, segments: [splitLeft, splitRight, ...restSegs] };
    const origDetail = { ...h.state.detail, segments: [...h.state.detail.segments] };
    h.routes.set("POST /api/batches/A/segments/split", () => ({
      created_ordinals: [1, 4],
      op_id: "op-split-1",
      detail: splitDetail,
    }));
    Object.assign(h.deck, { duration: 3, _playheadSec: 1.5 });
    await h.splitCurrentSegment();
    await flushMicrotasks();
    assert.ok(revoked.includes(preSplitBlobUrl), "切句后未清空旧预取缓存");

    // 切句后新 N+1（A/4.wav）已进入缓存，执行结构性撤销后同样清空并 revoke
    const postSplitBlobUrl = app.resolvePrefetchedMediaUrl(app.mediaUrl("A/4.wav"));
    assert.match(postSplitBlobUrl, /^blob:test-prefetch\//);
    h.routes.set("POST /api/batches/A/undo-edit", () => ({ detail: origDetail }));
    await h.undoLast();
    await flushMicrotasks();
    assert.ok(revoked.includes(postSplitBlobUrl), "结构性撤销后未清空旧预取缓存");

    h.deck.destroy();
  } finally {
    app.clearPrefetchedMediaCache();
    globalThis.fetch = prevFetch;
    URL.createObjectURL = prevCreateObjectURL;
    URL.revokeObjectURL = prevRevokeObjectURL;
  }
});

await check("Batch 4B：移除已下线的双路合流追加校验开关，旧设置含 branch_validation 时安全忽略且提交不含该字段", async () => {
  assert.equal(Object.prototype.hasOwnProperty.call(app.store.settings, "branch_validation"), false);

  const prevAppSettings = app.store.settings;
  try {
    app.syncSettings({ ...prevAppSettings, branch_validation: true });
  } finally {
    app.store.settings = prevAppSettings;
    app.applyAppearance(prevAppSettings);
  }

  const extract = harness();
  extract.ctx.store.bootstrap = {
    inspection: {
      asr_models: [{ id: "whisper_turbo", engine: "whisper", label: "Whisper Turbo", ready: true, default: true }],
    },
  };
  Object.assign(extract.ctx.store.settings, { branch_validation: true });
  extract.routes.set("POST /api/jobs/start", () => ({ id: "job-b4b" }));
  const extractView = initExtractView(extract.root, extract.ctx);

  const extractDom = new ReviewMarkup();
  extractDom.innerHTML = extract.root.innerHTML;
  assert.equal(extractDom.querySelector("#opt-branch"), null);
  assert.doesNotMatch(extract.root.innerHTML, /opt-branch|branch_validation|双路合流/);
  assert.equal(extract.root.nodes.has("#opt-branch"), false);
  for (const id of ["#opt-overlap", "#opt-singing", "#opt-all-sent", "#opt-cleanup"]) {
    assert.ok(extractDom.querySelector(id), "提取页缺失同组开关 " + id);
  }
  assert.equal(Object.prototype.hasOwnProperty.call(extractView.state.options, "branch_validation"), false);

  extract.ctx.bus.emit("settings:change", {
    ...extract.ctx.store.settings,
    branch_validation: true,
    use_overlap_detector: false,
  });
  assert.equal(extract.root.nodes.has("#opt-branch"), false);
  assert.equal(extractView.state.options.use_overlap_detector, false);
  assert.equal(extract.$("opt-overlap").checked, false);
  assert.equal(Object.prototype.hasOwnProperty.call(extractView.state.options, "branch_validation"), false);

  await extractView.handleNativeDrop(["C:/media/ep01.mkv"], { zone: "targets" });
  await extract.$("btn-start-job").fire("click");
  const [jobPayload] = extract.requests("POST /api/jobs/start");
  assert.ok(jobPayload, "未触发提取任务提交");
  assert.equal(Object.prototype.hasOwnProperty.call(jobPayload, "branch_validation"), false);
  assert.equal(Object.prototype.hasOwnProperty.call(jobPayload.options, "branch_validation"), false);
  assert.equal(jobPayload.options.use_overlap_detector, false);

  const settings = harness();
  Object.assign(settings.ctx.store.settings, { branch_validation: true });
  initSettingsView(settings.root, settings.ctx);

  const settingsDom = new ReviewMarkup();
  settingsDom.innerHTML = settings.root.innerHTML;
  assert.equal(settingsDom.querySelector("#set-branch"), null);
  assert.doesNotMatch(settings.root.innerHTML, /set-branch|branch_validation|双路合流/);
  assert.equal(settings.root.nodes.has("#set-branch"), false);
  for (const id of ["#set-overlap", "#set-singing", "#set-cleanup"]) {
    assert.ok(settingsDom.querySelector(id), "设置页缺失同组开关 " + id);
  }

  Object.assign(settings.ctx.store.settings, { branch_validation: true, use_overlap_detector: false });
  settings.ctx.bus.emit("settings:change", settings.ctx.store.settings);
  assert.equal(settings.root.nodes.has("#set-branch"), false);
  assert.equal(settings.$("set-overlap").checked, false);
});

await check("Package 1 P0-1：标注项写入 audio_rel，409 冲突严格按完整路径防跨人物同名串写并拦截缺失 audio_rel 的同名旧条目", async () => {
  const h = review();
  const makeSeg = (ordinal, speaker, rel) => ({
    ordinal, filename: "001.wav", relative: rel, path: "A/" + rel, audio_file: "A/" + rel,
    duration: 3, text: speaker + "台词", speaker_label: speaker, row: { audio_file: rel },
    is_seed: true, seed_auto: true,
  });
  const aliceSeg = makeSeg(1, "Alice", "speakers/Alice/001.wav");
  const bobSeg = makeSeg(2, "Bob", "speakers/Bob/001.wav");
  h._applyBatchDetail({
    ...h.state.detail,
    review_revision: 1,
    speakers: [{ speaker_label: "Alice" }, { speaker_label: "Bob" }],
    segments: [aliceSeg, bobSeg],
    reviews: {},
  }, { keepOrdinal: 1 });

  h.ctx.store.settings.auto_next_on_rate = false;
  await h.applyDecision("correct");
  assert.equal(h.state.reviews[1].audio_rel, "speakers/Alice/001.wav");

  // 场景 A：409 时服务端 #1 已变为 speakers/Bob/001.wav（同名 001.wav），严格按 audio_rel 拒绝串写
  const bobServerRev = { ordinal: 1, filename: "001.wav", audio_rel: "speakers/Bob/001.wav", label: "wrong" };
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    review_revision: 2,
    segments: [{ ...bobSeg, ordinal: 1 }, { ...aliceSeg, ordinal: 2 }],
    reviews: { 1: bobServerRev },
  }));
  h.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision === 1) throw Object.assign(new Error("标注版本冲突"), { status: 409, code: "review_conflict" });
    return { review_revision: 3 };
  });
  const saveResA = await h.sync.saveNow(true);
  assert.equal(saveResA, false);
  assert.equal(h.requests(reviewPost).length, 1);
  assert.deepEqual(h.state.reviews[1], bobServerRev);
  assert.ok(h.messages.some((m) => m.level === "warn" && /后台变更/.test(m.message)));

  // 场景 B：旧条目缺少 audio_rel 且同批次存在多目录同名 001.wav -> 身份不可确认，安全提示并中止错误迁移
  const hLegacy = review();
  hLegacy._applyBatchDetail({
    ...hLegacy.state.detail,
    review_revision: 1,
    speakers: [{ speaker_label: "Alice" }, { speaker_label: "Bob" }],
    segments: [aliceSeg, bobSeg],
    reviews: { 1: { ordinal: 1, filename: "001.wav", label: "skip" } },
  }, { keepOrdinal: 1 });
  hLegacy.state.reviews[1] = { ordinal: 1, filename: "001.wav", label: "correct" };
  hLegacy.sync.markDirty(1);
  const srvRev = { ordinal: 1, filename: "001.wav", audio_rel: "speakers/Bob/001.wav", label: "wrong" };
  hLegacy.routes.set("GET /api/batches/A", () => ({
    ...hLegacy.state.detail,
    review_revision: 2,
    segments: [{ ...bobSeg, ordinal: 1 }, { ...aliceSeg, ordinal: 2 }],
    reviews: { 1: srvRev },
  }));
  hLegacy.routes.set(reviewPost, () => {
    throw Object.assign(new Error("标注版本冲突"), { status: 409, code: "review_conflict" });
  });
  const saveResB = await hLegacy.sync.saveNow(true);
  assert.equal(saveResB, false);
  assert.equal(hLegacy.requests(reviewPost).length, 1);
  assert.deepEqual(hLegacy.state.reviews[1], srvRev);
  assert.ok(hLegacy.messages.some((m) => m.level === "warn" && /缺少路径标识/.test(m.message)));
});

await check("Package 1 P1-2：改短边界且无可用 STT（前置识别或后端返回 stt_unavailable）时保留人工草稿并警告提示", async () => {
  // 场景 A：后端动态返回 reason: "stt_unavailable" -> 恢复原人工校对稿并提示待复核
  const h = review();
  const sttEp = "POST /api/batches/A/stt";
  h.routes.set(sttEp, () => ({ started: false, queued: 0, ordinals: [], reason: "stt_unavailable" }));
  await h.edit("手工精修台词");
  await h.$("exp-save-review-btn").fire("click");
  const run = scheduleBoundaryStt(h, 0.3);
  await run();
  assert.equal(h.state.reviews[1].revised_text, "手工精修台词");
  assert.equal(h.state.reviews[1].boundary_stt_auto, undefined);
  assert.ok(h.sync.hasManualText(1));
  assert.ok(h.messages.some((m) => m.level === "warn" && /无可用语音识别引擎/.test(m.message)));

  // 场景 B：bootstrap 已知无可用 ASR 模型 -> 调整边界时绝不清空人工稿，也不再发无效自动 STT
  const hPre = review();
  hPre.ctx.store.bootstrap = { inspection: { asr_models: [{ id: "whisper_turbo", engine: "whisper", ready: false }] } };
  hPre.routes.set(sttEp, () => assert.fail("已知无可用 STT 时不应自动请求 /stt"));
  await hPre.edit("离线手工稿");
  await hPre.$("exp-save-review-btn").fire("click");
  hPre.deck.callbacks.onBoundaryChange(0.25, -0.1);
  assert.equal(hPre.state.reviews[1].revised_text, "离线手工稿");
  assert.deepEqual(hPre.requests(sttEp), []);
  assert.ok(hPre.messages.some((m) => m.level === "warn" && /保留原人工校对稿/.test(m.message)));
});

await check("Package 1 P0-4：结构编辑与撤销携带 expected_structure_revision，遇 409 review_conflict 提示并自动刷新批次详情", async () => {
  const h = review();
  h._applyBatchDetail({ ...h.state.detail, structure_revision: "struct-v1", review_revision: 1 }, { keepSpeaker: true, keepOrdinal: 1 });
  Object.assign(h.deck, { duration: 3, _playheadSec: 1.5, spanSelect: [0.5, 1.2] });

  const splitEp = "POST /api/batches/A/segments/split";
  const mergeEp = "POST /api/batches/A/segments/merge";
  const exciseEp = "POST /api/batches/A/segments/excise";
  const createEp = "POST /api/batches/A/segments/create";
  const reassignEp = "POST /api/batches/A/segments/reassign";
  const renameEp = "POST /api/batches/A/speakers/rename";
  const spkMergeEp = "POST /api/batches/A/speakers/merge";
  const undoEp = "POST /api/batches/A/undo-edit";

  // 1) split 携带 expected_structure_revision 且遇 409 review_conflict 时自动刷新详情到 struct-v2
  h.routes.set(splitEp, () => {
    throw Object.assign(new Error("结构已变化"), { status: 409, code: "review_conflict" });
  });
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    structure_revision: "struct-v2",
    review_revision: 2,
  }));
  await h.splitCurrentSegment();
  assert.equal(h.requests(splitEp)[0].expected_structure_revision, "struct-v1");
  assert.equal(h.requests("GET /api/batches/A").length, 1);
  assert.equal(h.state.detail.structure_revision, "struct-v2");
  assert.ok(h.messages.some((m) => m.level === "warn" && /结构已在后台变化/.test(m.message)));

  // 2) merge / excise / create / reassign / rename / speaker-merge / undo-edit 均携带最新 expected_structure_revision
  h.routes.set(mergeEp, () => ({ merged_ordinal: 1, op_id: "op-m", detail: { ...h.state.detail, structure_revision: "struct-v3" } }));
  h.state.selectedSegIndices = new Set([0, 1]);
  await h.ops.mergeSelectedSegments();
  assert.equal(h.requests(mergeEp)[0].expected_structure_revision, "struct-v2");

  h.routes.set(createEp, () => ({ created_ordinal: 1, op_id: "op-c", detail: { ...h.state.detail, structure_revision: "struct-v4" } }));
  h.deck.spanSelect = [0.2, 1.0];
  await h.ops.createSegmentFromSpan();
  assert.equal(h.requests(createEp)[0].expected_structure_revision, "struct-v3");

  h.routes.set(exciseEp, () => ({ ordinal: 1, duration: 2.2, op_id: "op-e", detail: { ...h.state.detail, structure_revision: "struct-v5" } }));
  h.deck.spanSelect = [0.2, 0.8];
  await h.ops.exciseSelectedSpan();
  assert.equal(h.requests(exciseEp)[0].expected_structure_revision, "struct-v4");

  h.routes.set(reassignEp, () => ({ op_id: "op-r", detail: { ...h.state.detail, structure_revision: "struct-v6" } }));
  await h.actions.reassignSegmentsToSpeaker([1], "Empty");
  assert.equal(h.requests(reassignEp)[0].expected_structure_revision, "struct-v5");

  h.ctx.modal.prompt = async () => "AliceRenamed";
  h.routes.set(renameEp, () => ({
    renamed_to: "AliceRenamed",
    op_id: "op-ren",
    detail: {
      ...h.state.detail,
      structure_revision: "struct-v7",
      speakers: [{ speaker_label: "AliceRenamed" }, { speaker_label: "Empty" }],
      segments: h.state.detail.segments.map((s) => ({ ...s, speaker_label: "AliceRenamed" })),
    },
  }));
  await h.seed.renameActiveSpeaker();
  assert.equal(h.requests(renameEp)[0].expected_structure_revision, "struct-v6");

  h.routes.set(spkMergeEp, () => ({
    op_id: "op-sm",
    detail: { ...h.state.detail, structure_revision: "struct-v8" },
  }));
  await h.seed.mergeActiveSpeaker();
  const spkMergeHandle = h.ctx.modal.handle;
  spkMergeHandle.body.querySelector("#spk-merge-target").value = "Empty";
  await h.ctx.modal.options.footerButtons.at(-1).onClick(spkMergeHandle);
  assert.equal(h.requests(spkMergeEp)[0].expected_structure_revision, "struct-v7");

  h.routes.set(undoEp, () => {
    throw Object.assign(new Error("结构版本冲突"), { status: 409, code: "review_conflict" });
  });
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    structure_revision: "struct-v9",
    structure_undo_ids: [],
  }));
  await h.undoLast();
  assert.equal(h.requests(undoEp)[0].expected_structure_revision, "struct-v8");
  assert.equal(h.state.detail.structure_revision, "struct-v9");
});

await check("Package 1 P1-3：合批导出检查所有选中批次（含非当前批次）的在途 STT，并妥善呈现后端 409 BusyError", async () => {
  const h = review();
  h.routes.set("GET /api/batches", () => [
    { name: "A", accepted_count: 3, stt_pending: false },
    { name: "B", accepted_count: 2 },
    { name: "C", accepted_count: 2, stt_pending: true },
  ]);
  h.routes.set("GET /api/batches/B", () => ({
    name: "B",
    speakers: [],
    reviews: {},
    segments: [{ ordinal: 1, filename: "b1.wav", view: "A", stt_pending: true, row: { accepted: true } }],
  }));
  await h.openCorpusMergeModal();
  const { handle, options } = h.ctx.modal;
  const submit = options.footerButtons.find((btn) => btn.onClick);
  const selected = { checked: true, dataset: { mergeKind: "batch", batch: "B" } };
  handle.body.querySelector("#cm-batch-list").querySelectorAll = (sel) =>
    sel === 'input[type="checkbox"]:checked' ? [selected] : [];

  // 非当前批次 B 的详情中含 stt_pending 片段 -> 拦截，不弹保存框
  await submit.onClick(handle);
  assert.equal(h.requests("GET /api/batches/B").length, 1);
  assert.deepEqual(h.requests("POST /api/dialog/save-file"), []);
  assert.ok(h.messages.some((m) => m.level === "warn" && /B.*自动识别台词/.test(m.message)));

  // 非当前批次 C 的 summary 标明 stt_pending: true -> 直接拦截，不需额外 GET
  selected.dataset = { mergeKind: "batch", batch: "C" };
  await submit.onClick(handle);
  assert.deepEqual(h.requests("POST /api/dialog/save-file"), []);
  assert.ok(h.messages.some((m) => m.level === "warn" && /C.*自动识别台词/.test(m.message)));

  // 后端返回 409 BusyError -> 解除忙状态并以 warn 清晰展示后端消息
  h.routes.set("GET /api/batches/B", () => ({
    name: "B",
    speakers: [],
    reviews: {},
    segments: [{ ordinal: 1, filename: "b1.wav", view: "A", stt_pending: false, row: { accepted: true } }],
  }));
  h.routes.set("POST /api/dialog/save-file", () => "C:/merged.zip");
  h.routes.set("POST /api/corpus/merge", () => {
    throw Object.assign(new Error("批次 B 正在进行语音识别，请稍后再合并"), { status: 409 });
  });
  selected.dataset = { mergeKind: "batch", batch: "B" };
  await submit.onClick(handle);
  assert.equal(h.state.exportBusy, false);
  assert.ok(h.messages.some((m) => m.level === "warn" && /批次 B 正在进行语音识别/.test(m.message)));
});

await check("Package 1 P2-3：更新重启与切换运行库重启前统一调用 flushBeforeClose，保存失败时中止自动重启", async () => {
  const makeModalHarness = (flushResult) => {
    const h = harness();
    const baseModal = modalHost();
    const origOpen = baseModal.open.bind(baseModal);
    baseModal.open = (options) => {
      const handle = origOpen(options);
      handle.body = new ReviewMarkup("div");
      handle.body.innerHTML = options.bodyHtml || "";
      handle.footer = new ReviewMarkup("div");
      return handle;
    };
    let flushCalls = 0;
    h.ctx.modal = baseModal;
    h.ctx.store.controllers = {
      review: {
        flushBeforeClose: async () => {
          flushCalls += 1;
          return flushResult;
        },
      },
    };
    return { ...h, getFlushCalls: () => flushCalls };
  };

  // 1) 更新弹窗「下载更新并重启」：flushBeforeClose 失败 -> 中止，不发 /api/updates/apply
  const hUpdFail = makeModalHarness(false);
  hUpdFail.routes.set("GET /api/updates/check", () => ({
    has_update: true, has_code_update: true, is_newer_version: true,
    current_version: "1.4.0", remote_version: "1.5.0", download_size: "100 KB",
    changed_files: [{ path: "launcher/web/app.js", action: "modify" }], removed_files: [], changelog: [],
  }));
  hUpdFail.routes.set("POST /api/updates/apply", () => ({ started: true }));
  await openUpdaterModal(hUpdFail.ctx);
  await hUpdFail.ctx.modal.handle.footer.children.at(-1).fire("click");
  assert.equal(hUpdFail.getFlushCalls(), 1);
  assert.deepEqual(hUpdFail.requests("POST /api/updates/apply"), []);
  assert.ok(hUpdFail.messages.some((m) => m.level === "error" && /未保存的审听编辑/.test(m.message)));
  hUpdFail.ctx.modal.handle.close();

  // 2) 更新弹窗「仅下载不重启」不阻断，而「下载更新并重启」在 flush 成功后正常提交
  const hUpdOk = makeModalHarness(true);
  hUpdOk.routes.set("GET /api/updates/check", () => ({
    has_update: true, has_code_update: true, is_newer_version: true,
    current_version: "1.4.0", remote_version: "1.5.0", download_size: "100 KB",
    changed_files: [{ path: "launcher/web/app.js", action: "modify" }], removed_files: [], changelog: [],
  }));
  hUpdOk.routes.set("POST /api/updates/apply", () => ({ started: true }));
  await openUpdaterModal(hUpdOk.ctx);
  await hUpdOk.ctx.modal.handle.footer.children.at(-1).fire("click");
  assert.equal(hUpdOk.getFlushCalls(), 1);
  assert.equal(hUpdOk.requests("POST /api/updates/apply").length, 1);
  hUpdOk.ctx.modal.handle.close();

  // 3) 切换运行库并重启：flushBeforeClose 失败 -> 中止，不发 /api/runtime/switch
  const hRtFail = harness();
  let rtFlushCalls = 0;
  hRtFail.ctx.store.bootstrap = {
    runtime: { cuda_available: true, torch: "2.5.1+cu118" },
    inspection: {
      runtime_compat: {
        current_profile: "cu118",
        recommended_profile: "cu128",
        profiles: [
          { id: "cu118", label: "CUDA 11.8", supported: true },
          { id: "cu128", label: "CUDA 12.8", supported: true },
        ],
      },
    },
  };
  hRtFail.ctx.store.controllers = {
    review: {
      flushBeforeClose: async () => {
        rtFlushCalls += 1;
        return false;
      },
    },
  };
  hRtFail.routes.set("POST /api/runtime/switch", () => ({ started: true }));
  openRuntimeSwitchModal(hRtFail.ctx);
  const rtHandle = hRtFail.ctx.modal.handle;
  rtHandle.body.querySelector("#rt-switch-relaunch").checked = true;
  const confirmSwitchBtn = hRtFail.ctx.modal.options.footerButtons.at(-1);
  await confirmSwitchBtn.onClick(rtHandle);
  assert.equal(rtFlushCalls, 1);
  assert.deepEqual(hRtFail.requests("POST /api/runtime/switch"), []);
  assert.ok(hRtFail.messages.some((m) => m.level === "error" && /未保存的审听编辑/.test(m.message)));
  rtHandle.close();
});

await check("Package 3 #1：全视图统一 6 张决策卡无 #rev-allspk-pad，全部/未归属按 1 弹改归菜单、按 2 标非目标且可再次按 2 取消", async () => {
  const h = reviewWithShortcuts();
  const grid = new ReviewMarkup("div");
  grid.id = "rev-decision-grid";
  h.root.nodes.set("#rev-decision-grid", grid);
  h._applyBatchDetail({
    ...h.state.detail,
    speakers: [
      { speaker_label: "Alice", reviewable_count: 2 },
      { speaker_label: "Bob", reviewable_count: 1 },
    ],
    segments: [
      { ...h.state.detail.segments[0], ordinal: 1, speaker_label: "", view: "remaining", speaker_kind: "remaining" },
      { ...h.state.detail.segments[1], ordinal: 2, speaker_label: "Alice" },
      { ...h.state.detail.segments[2], ordinal: 3, speaker_label: "Bob" },
    ],
    reviews: {},
  }, { keepOrdinal: 1 });

  // 全部人物视图：必须是 6 张标准决策卡，彻底移除 #rev-allspk-pad / #rev-allspk-select
  assert.equal(h.state.speakerFilterMode, "all");
  h.deckView.renderDecisionGrid();
  assert.equal(grid.querySelector("#rev-allspk-pad"), null);
  assert.equal(grid.querySelector("#rev-allspk-select"), null);
  assert.deepEqual(
    grid.querySelectorAll("[data-label]").map((el) => el.dataset.label),
    ["correct", "wrong", "partial", "singing", "overlap", "skip"]
  );

  // 未归属片段按 1 -> 自动弹出顶部人物改归菜单 + 轻提示
  h.keydown({ key: "1", preventDefault() {} });
  assert.equal(h.deckView.isSpeakerPickerOpen(), true);
  assert.ok(h.messages.some((m) => m.level === "info" && /未归属片段/.test(m.message)));
  h.deckView.closeSpeakerPicker();

  // 按 2 -> 直接标为 wrong（非目标），再次按 2 -> 取消标注
  h.ctx.store.settings.auto_next_on_rate = false;
  h.keydown({ key: "2", preventDefault() {} });
  assert.equal(h.state.reviews[1].label, "wrong");
  h.keydown({ key: "2", preventDefault() {} });
  assert.equal(h.state.reviews[1], undefined);
  document.body.children.findLast((el) => el.id === "rev-spk-picker")?.remove();
});

await check("Package 3 #2：顶部胶囊与快捷键 M 弹出人物搜索菜单（最近 3 人置顶/当前置灰/键盘选人）+ 多选批量改归 + Ctrl+Z 一步撤销", async () => {
  const h = reviewWithShortcuts();
  h.ctx.store.settings.auto_next_on_rate = true;
  const speakers = [
    { speaker_label: "Alice", reviewable_count: 2 },
    { speaker_label: "Bob", reviewable_count: 1 },
    { speaker_label: "Carol", reviewable_count: 1 },
  ];
  const segs = [
    { ...h.state.detail.segments[0], ordinal: 1, speaker_label: "Alice" },
    { ...h.state.detail.segments[1], ordinal: 2, speaker_label: "Alice" },
    { ...h.state.detail.segments[2], ordinal: 3, speaker_label: "Bob" },
  ];
  h._applyBatchDetail({ ...h.state.detail, structure_revision: "s1", speakers, segments: segs, reviews: {} },
    { keepSpeaker: true, keepOrdinal: 1 });
  h.state.activeSpeaker = "Alice";
  h.list.rebuildFiltered(false);
  h.deckView.renderDeck();

  const pill = h.$("deck-spk-pill");
  assert.equal(pill.classList.contains("is-hidden"), false);
  assert.equal(pill.disabled, false);

  // 按快捷键 M 打开人物改归菜单，Alice（当前）应置灰禁用
  h.keydown({ key: "m", preventDefault() {} });
  assert.equal(h.deckView.isSpeakerPickerOpen(), true);
  const picker = document.body.children.findLast((el) => el.id === "rev-spk-picker");
  const listEl = picker.children.find((el) => el.id === "rev-spk-picker-list");
  const searchEl = picker.children.find((el) => el.className?.includes("spk-picker-search-wrap")).children[0];
  assert.equal(listEl.children.find((b) => b.dataset.targetSpeaker === "Alice").disabled, true);
  assert.equal(listEl.children.find((b) => b.dataset.targetSpeaker === "Bob").disabled, false);

  // 搜索过滤 "car" -> 仅显示 Carol，按 Enter 确认归入 Carol；单人物视图自动顺延到 Alice 的下一句 (#2)
  const reassignEp = "POST /api/batches/A/segments/reassign";
  let reassignSeq = 1;
  h.routes.set(reassignEp, ({ ordinals, target_speaker }) => {
    const seq = ++reassignSeq;
    return {
      op_id: "op-reassign-" + seq,
      detail: {
        ...h.state.detail,
        structure_revision: "s" + seq,
        segments: h.state.detail.segments.map((s) =>
          ordinals.includes(s.ordinal) ? { ...s, speaker_label: target_speaker } : s
        ),
      },
    };
  });
  searchEl.value = "car";
  await searchEl.fire("input");
  assert.deepEqual(listEl.children.map((b) => b.dataset.targetSpeaker), ["Carol"]);
  await searchEl.fire("keydown", { key: "Enter" });
  await tick();
  assert.equal(h.deckView.isSpeakerPickerOpen(), false);
  assert.deepEqual(h.requests(reassignEp)[0], {
    ordinals: [1], target_speaker: "Carol", expected_structure_revision: "s1",
  });
  assert.deepEqual(h.state.recentReassignSpeakers, ["Carol"]);
  assert.equal(h.state.detail.segments[h.state.currentSegIndex].ordinal, 2);

  // 再次打开菜单时，最近移入的 Carol 应置顶排在第一位
  await pill.fire("click");
  assert.equal(listEl.children[0].dataset.targetSpeaker, "Carol");
  await searchEl.fire("keydown", { key: "Escape" });
  assert.equal(h.deckView.isSpeakerPickerOpen(), false);

  // 多选批量改归：点击「改归到…」一次提交多个 ordinals，并支持 Ctrl+Z 一步撤销
  h.state.activeSpeaker = "";
  h.list.rebuildFiltered(false);
  h.state.selectedSegIndices = new Set([0, 1]);
  h.list.renderVirtualRows();
  h.$("rev-reassign-segs-btn").classList.remove("is-hidden");
  await h.$("rev-reassign-segs-btn").fire("click");
  assert.equal(h.deckView.isSpeakerPickerOpen(), true);
  const bobBtn = listEl.children.find((b) => b.dataset.targetSpeaker === "Bob");
  await bobBtn.fire("click");
  await tick();
  assert.deepEqual(h.requests(reassignEp)[1], {
    ordinals: [1, 2], target_speaker: "Bob", expected_structure_revision: "s2",
  });
  assert.deepEqual(h.state.recentReassignSpeakers, ["Bob", "Carol"]);

  const undoEp = "POST /api/batches/A/undo-edit";
  h.routes.set(undoEp, () => ({ detail: { ...h.state.detail, structure_revision: "s1", segments: segs } }));
  await h.undoLast();
  assert.deepEqual(h.requests(undoEp), [{ op_id: "op-reassign-3", expected_structure_revision: "s3" }]);
  picker.remove();
});

await check("Package 3 #3：拖拽左侧单句或多选片段到顶部具名角色胶囊高亮提示并松手归入，非法落点被拒绝", async () => {
  const h = review();
  const origCaps = h.$("rev-speaker-capsules");
  const speakers = [
    { speaker_label: "Alice", reviewable_count: 2 },
    { speaker_label: "Bob", reviewable_count: 1 },
    { speaker_label: "_minor_speakers", kind: "minor", reviewable_count: 1 },
  ];
  const segs = [
    { ...h.state.detail.segments[0], ordinal: 1, speaker_label: "Alice" },
    { ...h.state.detail.segments[1], ordinal: 2, speaker_label: "Alice" },
    { ...h.state.detail.segments[2], ordinal: 3, speaker_label: "Bob" },
  ];
  h._applyBatchDetail({ ...h.state.detail, structure_revision: "d1", speakers, segments: segs, reviews: {} },
    { keepSpeaker: true, keepOrdinal: 1 });

  // 验证片段行具备 draggable="true"
  assert.equal(h.row(0).getAttribute("draggable"), "true");

  // 多选第 0、1 句并拖动第 0 句 -> 一次拖走两段 [1, 2]
  h.state.selectedSegIndices = new Set([0, 1]);
  const transfer = { data: new Map(), effectAllowed: "", dropEffect: "", setData(k, v) { this.data.set(k, v); }, getData(k) { return this.data.get(k) || ""; } };
  await h.viewport.fire("dragstart", { target: h.row(0), dataTransfer: transfer });
  assert.deepEqual(h.state.dragReassign.ordinals, [1, 2]);
  assert.equal(h.state.dragReassign.allSameSpeaker, "Alice");

  // 拖到非法落点（全部人物 / 当前角色 Alice / _minor_speakers）均不触发 preventDefault
  for (const invalid of [
    { spk: "", spkMode: "all" },
    { spk: "Alice", spkMode: "speaker" },
    { spk: "_minor_speakers", spkMode: "speaker" },
    { spk: "", spkMode: "unassigned" },
  ]) {
    const cap = new ReviewMarkup("button");
    cap.className = "speaker-capsule" + (invalid.spk === "_minor_speakers" ? " is-minor" : "");
    Object.assign(cap.dataset, invalid);
    let prevented = false;
    await origCaps.fire("dragover", { target: cap, dataTransfer: transfer, preventDefault() { prevented = true; } });
    assert.equal(prevented, false);
    assert.equal(cap.classList.contains("is-drop-over"), false);
  }

  // 拖到合法目标胶囊 Bob -> 高亮 is-drop-over + 提示「松手归入 Bob」，松手调用 /segments/reassign
  const bobCap = new ReviewMarkup("button");
  bobCap.className = "speaker-capsule";
  Object.assign(bobCap.dataset, { spk: "Bob", spkMode: "speaker" });
  let bobPrevented = false;
  await origCaps.fire("dragover", { target: bobCap, dataTransfer: transfer, preventDefault() { bobPrevented = true; } });
  assert.equal(bobPrevented, true);
  assert.equal(bobCap.classList.contains("is-drop-over"), true);
  assert.equal(bobCap.dataset.dropHint, "松手归入 Bob");

  const reassignEp = "POST /api/batches/A/segments/reassign";
  h.routes.set(reassignEp, () => ({
    op_id: "op-drag-1",
    detail: { ...h.state.detail, structure_revision: "d2" },
  }));
  await origCaps.fire("drop", { target: bobCap, dataTransfer: transfer });
  await tick();
  assert.deepEqual(h.requests(reassignEp), [
    { ordinals: [1, 2], target_speaker: "Bob", expected_structure_revision: "d1" },
  ]);
  assert.equal(h.state.dragReassign, null);
});

await check("Package 3 #4：可选底部台词编辑栏默认关闭，偏好设置开关控制显隐、与行内编辑实时同步、关窗前刷盘保存", async () => {
  assert.equal(app.store.settings.review_show_bottom_transcript, false);

  // 设置页开关默认未勾选，切换后提交 review_show_bottom_transcript
  const s = settingsWithPendingWrites();
  const toggle = s.$("set-bottom-transcript");
  assert.equal(toggle.checked, false);
  toggle.checked = true;
  const savingPref = toggle.fire("change");
  await tick();
  assert.deepEqual(s.writes[0].patch, { review_show_bottom_transcript: true });
  s.writes[0].resolve();
  await savingPref;

  // 审听页默认隐藏底部台词栏
  const h = reviewWithShortcuts();
  const bar = h.$("rev-bottom-transcript-bar");
  const bottomInput = h.$("rev-bottom-transcript-input");
  h.deckView.renderDeck();
  assert.equal(bar.classList.contains("is-hidden"), true);

  // 开启设置后立即显示并填充当前句台词
  h.ctx.store.settings.review_show_bottom_transcript = true;
  h.ctx.bus.emit("settings:change", h.ctx.store.settings);
  assert.equal(bar.classList.contains("is-hidden"), false);
  assert.equal(bottomInput.value, "台词1");

  // 左侧行内编辑输入实时同步到底部台词栏
  const inlineInput = await h.beginEdit();
  await h.typeText(inlineInput, "行内同步草稿");
  assert.equal(bottomInput.value, "行内同步草稿");
  await h.viewport.fire("keydown", { target: inlineInput, key: "Enter" });
  assert.equal(h.state.reviews[1].revised_text, "行内同步草稿");
  assert.equal(bottomInput.value, "行内同步草稿");

  // 在底部台词栏编辑后直接调用 flushBeforeClose -> 自动提交草稿并落盘
  bottomInput.value = "底部栏精修台词";
  await bottomInput.fire("input");
  assert.equal(h.state.bottomTranscriptDirty, true);
  assert.equal(h.sync.hasUnsavedTranscriptForOrd(1), true);
  const flushed = await h.flushBeforeClose();
  assert.equal(flushed, true);
  assert.equal(h.requests(reviewPost).at(-1).reviews[1].revised_text, "底部栏精修台词");
  assert.equal(h.preview(), "底部栏精修台词");

  // Ctrl+Z 撤销恢复为上一次的「行内同步草稿」并同步底部栏
  h.keydown({ key: "z", ctrlKey: true, preventDefault() {} });
  await tick();
  assert.equal(h.preview(), "行内同步草稿");
  assert.equal(bottomInput.value, "行内同步草稿");

  // 部分混入片段显示保留段提示，Escape 取消不标脏
  h.state.reviews[1] = {
    ordinal: 1, filename: "1.wav", audio_rel: "1.wav", label: "partial",
    partial_intervals: [[1, 2]], partial_text: "前段\n后段",
  };
  h.deckView.renderDeck();
  assert.equal(bar.classList.contains("is-partial"), true);
  assert.equal(bottomInput.value, "前段 ;; 后段");
  bottomInput.value = "临时取消稿";
  await bottomInput.fire("input");
  await bottomInput.fire("keydown", { key: "Escape" });
  assert.equal(bottomInput.value, "前段 ;; 后段");
  assert.equal(h.state.bottomTranscriptDirty, false);
});

await check("冷审 P1 #1：无本地标注行内编辑中遇 409 换音频或同音频合并均不删除服务端人工台词", async () => {
  // 场景 A：409 时服务端 #1 已换为另一份音频（同文件名不同目录），绝不删改服务端台词且清理失效行内编辑框
  const h = review();
  h.ctx.conflictRetryDelays = [0];
  const makeSeg = (ordinal, speaker, filename, rel) => ({
    ordinal, filename, relative: rel, path: "A/" + rel, audio_file: "A/" + rel,
    duration: 3, text: speaker + "原词", speaker_label: speaker, row: { audio_file: rel },
    is_seed: true, seed_auto: true,
  });
  const aliceSeg = makeSeg(1, "Alice", "001.wav", "speakers/Alice/001.wav");
  const bobSeg = makeSeg(2, "Bob", "001.wav", "speakers/Bob/001.wav");
  const seg3 = makeSeg(3, "Alice", "003.wav", "speakers/Alice/003.wav");
  h._applyBatchDetail({
    ...h.state.detail,
    review_revision: 1,
    speakers: [{ speaker_label: "Alice" }, { speaker_label: "Bob" }],
    segments: [aliceSeg, bobSeg, seg3],
    reviews: {},
  }, { keepOrdinal: 1 });

  const inputA = await h.beginEdit();
  assert.ok(inputA);
  await h.typeText(inputA, "输入中未提交草稿");
  assert.equal(h.state.reviews[1], undefined);

  h.state.reviews[3] = { ordinal: 3, filename: "003.wav", audio_rel: "speakers/Alice/003.wav", label: "correct" };
  h.sync.markDirty(3);

  const bobSrvRev = {
    ordinal: 1, filename: "001.wav", audio_rel: "speakers/Bob/001.wav", revised_text: "Bob服务端人工台词",
  };
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    review_revision: 2,
    segments: [{ ...bobSeg, ordinal: 1 }, { ...aliceSeg, ordinal: 2 }, seg3],
    reviews: { 1: bobSrvRev },
  }));
  h.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision === 1) throw Object.assign(new Error("版本冲突"), { status: 409, code: "review_conflict" });
    return { review_revision: 3 };
  });

  assert.equal(await h.sync.saveNow(true), true);
  assert.equal(h.state.reviews[1].revised_text, "Bob服务端人工台词");
  assert.equal(h.requests(reviewPost)[1].reviews[1].revised_text, "Bob服务端人工台词");
  assert.equal(h.state.inlineEditOrd, null);

  // 场景 B：同音频在行内编辑输入中（localEntry == null）遇 409，服务端已有新台词 -> 不删服务端文本且保留输入中的 <input>
  const hSame = review();
  hSame.ctx.conflictRetryDelays = [0];
  hSame._applyBatchDetail({ ...hSame.state.detail, review_revision: 1, reviews: {} }, { keepSpeaker: true, keepOrdinal: 1 });
  const inputSame = await hSame.beginEdit();
  await hSame.typeText(inputSame, "正在输入的新台词");
  assert.equal(hSame.state.reviews[1], undefined);

  hSame.state.reviews[2] = { ordinal: 2, filename: "2.wav", audio_rel: "2.wav", label: "correct" };
  hSame.sync.markDirty(2);

  const srvRevSame = { ordinal: 1, filename: "1.wav", audio_rel: "1.wav", revised_text: "另一窗口保存的台词" };
  hSame.routes.set("GET /api/batches/A", () => ({
    ...hSame.state.detail,
    review_revision: 2,
    reviews: { 1: srvRevSame },
  }));
  hSame.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision === 1) throw Object.assign(new Error("版本冲突"), { status: 409, code: "review_conflict" });
    return { review_revision: 3 };
  });

  assert.equal(await hSame.sync.saveNow(true), true);
  assert.equal(hSame.state.reviews[1].revised_text, "另一窗口保存的台词");
  assert.equal(hSame.requests(reviewPost)[1].reviews[1].revised_text, "另一窗口保存的台词");
  assert.equal(hSame.state.inlineEditOrd, 1);
  assert.equal(hSame.row(0).querySelector("input.seg-inline-edit"), inputSame);
  assert.equal(inputSame.value, "正在输入的新台词");
  await hSame.viewport.fire("keydown", { target: inputSame, key: "Escape" });
  assert.equal(hSame.preview(), "另一窗口保存的台词");
});

await check("冷审 P1 #2：STT 单句 SSE 版本号从 5 跳 7 或取消时不盲目推进基线，触发防抖同步且保存走 409 不覆盖第 2 句", async () => {
  // 场景 A：窗口 A 持有版本 5，窗口 B 保存第 2 句变为 6，STT 推送版本 7 -> 保持基线 5 并合并防抖同步；保存走 409 保留第 2 句
  const h = review();
  h.ctx.conflictRetryDelays = [0];
  const rev1Base = {
    ordinal: 1, filename: "1.wav", audio_rel: "1.wav", boundary_adjust: { left_delta: 0.1, right_delta: 0 },
  };
  h._applyBatchDetail({
    ...h.state.detail,
    review_revision: 5,
    reviews: { 1: rev1Base },
  }, { keepSpeaker: true, keepOrdinal: 1 });

  const sig = JSON.stringify([false, 0.1, 0, []]);
  const { timers } = captureTimers(() => {
    h.ctx.bus.emit("segment_stt", {
      batch: "A", ordinal: 1, audio_file: "1.wav", status: "done", target_field: "revised_text",
      auto: true, edit_sig: sig, text: "第1句STT自动稿", review_revision: 7,
    });
    h.ctx.bus.emit("segment_stt", {
      batch: "A", ordinal: 3, audio_file: "3.wav", status: "done", text: "第3句STT词", review_revision: 8,
    });
  });
  assert.equal(h.state.reviews[1].revised_text, "第1句STT自动稿");
  assert.equal(h.state.reviewRevision, 5);
  assert.equal([...timers.values()].filter((t) => t.delay === 120).length, 1);

  h.selectSegment(2, false);
  await h.edit("窗口A编辑第3句");
  const winBRev2 = { ordinal: 2, filename: "2.wav", audio_rel: "2.wav", revised_text: "窗口B修改第2句" };
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    review_revision: 8,
    reviews: {
      1: { ...rev1Base, revised_text: "第1句STT自动稿", boundary_stt_auto: true, stt_edit_sig: sig },
      2: winBRev2,
    },
  }));
  h.routes.set(reviewPost, ({ base_revision }) => {
    if (base_revision !== 8) throw Object.assign(new Error("版本冲突"), { status: 409, code: "review_conflict" });
    return { review_revision: 9 };
  });
  assert.deepEqual(await h.$("exp-save-review-btn").fire("click"), [true]);
  const posts = h.requests(reviewPost);
  assert.deepEqual(posts.map((p) => p.base_revision), [5, 8]);
  assert.equal(posts[1].reviews[2].revised_text, "窗口B修改第2句");
  assert.equal(posts[1].reviews[3].revised_text, "窗口A编辑第3句");
  assert.equal(h.state.reviewRevision, 9);

  // 场景 B：cancelled 且 review_revision > 当前版本时不推进；防抖回调在 segmentOpBusy 时跳过、空闲时同步合并
  const hSync = review();
  hSync._applyBatchDetail({ ...hSync.state.detail, review_revision: 5, reviews: {} }, { keepSpeaker: true, keepOrdinal: 1 });
  hSync.routes.set("GET /api/batches/A", () => ({
    ...hSync.state.detail,
    review_revision: 7,
    reviews: { 2: winBRev2 },
  }));
  const capCancel = captureTimers(() => {
    hSync.ctx.bus.emit("segment_stt", {
      batch: "A", ordinal: 1, audio_file: "1.wav", status: "cancelled", review_revision: 6,
    });
  });
  assert.equal(hSync.state.reviewRevision, 5);
  const cancelSyncTimer = [...capCancel.timers.values()].find((t) => t.delay === 120);
  assert.ok(cancelSyncTimer);
  hSync.state.segmentOpBusy = true;
  cancelSyncTimer.fn();
  await tick();
  assert.equal(hSync.requests("GET /api/batches/A").length, 0);
  hSync.state.segmentOpBusy = false;

  const capJump = captureTimers(() => {
    hSync.ctx.bus.emit("segment_stt", {
      batch: "A", ordinal: 1, audio_file: "1.wav", status: "done", text: "新原音台词", review_revision: 7,
    });
  });
  assert.equal(hSync.state.reviewRevision, 5);
  const jumpSyncTimer = [...capJump.timers.values()].find((t) => t.delay === 120);
  assert.ok(jumpSyncTimer);
  jumpSyncTimer.fn();
  await tick();
  assert.equal(hSync.requests("GET /api/batches/A").length, 1);
  assert.equal(hSync.state.reviewRevision, 7);
  assert.deepEqual(hSync.state.reviews[2], winBRev2);
});

await check("冷审 P1 #3：无 STT 时连续两次调边界、刚改词即调边界后自动保存、立即切批及 flushBeforeClose 均保住人工手稿", async () => {
  const sttEp = "POST /api/batches/A/stt";

  // 1) 连续调整两次边界 -> 第 2 次继承原暂存草稿并更新 sig，遇 stt_unavailable 仍恢复原人工稿
  const h1 = review();
  h1.routes.set(sttEp, () => ({ started: false, queued: 0, ordinals: [], reason: "stt_unavailable" }));
  await h1.edit("连续两次调边界人工稿");
  await h1.$("exp-save-review-btn").fire("click");
  h1.deck.callbacks.onBoundaryChange(0.15, 0);
  assert.equal(h1.state.reviews[1].revised_text, undefined);
  const runSecond = scheduleBoundaryStt(h1, 0.35);
  await runSecond();
  assert.equal(h1.state.reviews[1].revised_text, "连续两次调边界人工稿");
  assert.equal(h1.state.reviews[1].boundary_adjust.left_delta, 0.35);
  assert.ok(h1.sync.hasManualText(1));

  // 2) 刚改词（未保存）立即调边界 -> 自动保存清掉 manualVersions 后，stt_unavailable 仍凭单调 manualEditSeq 恢复手稿
  const h2 = review();
  h2.routes.set(sttEp, () => ({ started: false, queued: 0, ordinals: [], reason: "stt_unavailable" }));
  await h2.edit("刚改词即调边界手稿");
  const runAfterSave = scheduleBoundaryStt(h2, 0.25);
  await h2.sync.saveNow(true);
  assert.equal(h2.sync.manualTextCount, 0);
  await runAfterSave();
  assert.equal(h2.state.reviews[1].revised_text, "刚改词即调边界手稿");
  assert.ok(h2.sync.hasManualText(1));

  // 3) 调边界后立即切批 -> 等自动 STT 入队探活返回 stt_unavailable 恢复草稿，并再次刷盘落盘后才切到 B
  const h3 = review();
  const sttSwitch = deferred();
  h3.routes.set(sttEp, () => sttSwitch.promise);
  h3.routes.set("GET /api/batches/B", () => ({
    name: "B", segments: [], speakers: [], reviews: {}, manifest: {}, seed_overrides: {},
  }));
  await h3.edit("切批前手稿");
  await h3.$("exp-save-review-btn").fire("click");
  scheduleBoundaryStt(h3, 0.2);
  const switching = h3.loadBatchDetail("B");
  await tick();
  assert.equal(h3.requests(sttEp).length, 1);
  assert.equal(h3.requests("GET /api/batches/B").length, 0);
  sttSwitch.resolve({ started: false, queued: 0, ordinals: [], reason: "stt_unavailable" });
  assert.equal(await switching, true);
  const savedBeforeSwitch = h3.requests(reviewPost).at(-1);
  assert.equal(savedBeforeSwitch.reviews[1].revised_text, "切批前手稿");
  assert.equal(savedBeforeSwitch.reviews[1].boundary_adjust.left_delta, 0.2);
  assert.deepEqual(savedBeforeSwitch.manual_text_ordinals, [1]);
  assert.equal(h3.state.currentBatch, "B");

  // 4) 调边界后（含 /stt 请求已在途）立即 flushBeforeClose -> 等待探活恢复草稿并真正保存落盘
  const h4 = review();
  const sttClose = deferred();
  h4.routes.set(sttEp, () => sttClose.promise);
  await h4.edit("关窗前手稿");
  const runCloseAuto = scheduleBoundaryStt(h4, 0.3);
  const inFlightAuto = runCloseAuto();
  await tick();
  assert.equal(h4.requests(sttEp).length, 1);
  const closing = h4.flushBeforeClose();
  await tick();
  sttClose.resolve({ started: false, queued: 0, ordinals: [], reason: "stt_unavailable" });
  assert.equal(await closing, true);
  await inFlightAuto;
  const savedBeforeClose = h4.requests(reviewPost).at(-1);
  assert.equal(savedBeforeClose.reviews[1].revised_text, "关窗前手稿");
  assert.equal(savedBeforeClose.reviews[1].boundary_adjust.left_delta, 0.3);
  assert.deepEqual(savedBeforeClose.manual_text_ordinals, [1]);
  assert.equal(h4.state.reviews[1].revised_text, "关窗前手稿");
});

await check("冷审 P1 #4：结构刷新按 audio_rel 恢复多选、自动关闭旧选人弹窗并拒绝陈旧快照、种子导出带结构版本遇 409 刷新", async () => {
  const h = review();
  const makeSeg = (ordinal, rel, filename) => ({
    ordinal, filename, relative: rel, path: "A/" + rel, audio_file: "A/" + rel,
    duration: 3, text: "词" + ordinal, speaker_label: "Alice", row: { audio_file: rel },
    is_seed: true, seed_auto: true,
  });
  const s1 = makeSeg(1, "speakers/Alice/s1.wav", "s1.wav");
  const s2 = makeSeg(2, "speakers/Alice/s2.wav", "s2.wav");
  const s3 = makeSeg(3, "speakers/Alice/s3.wav", "s3.wav");
  h._applyBatchDetail({
    ...h.state.detail,
    structure_revision: "struct-1",
    speakers: [{ speaker_label: "Alice" }, { speaker_label: "Bob" }],
    segments: [s1, s2, s3],
    reviews: {},
  }, { keepSpeaker: true, keepOrdinal: 1 });

  // 选中 #1(s1.wav) 与 #2(s2.wav)，锚点在 #2，同时打开人物改归弹窗
  h.state.selectedSegIndices = new Set([0, 1]);
  h.state.lastAnchorSegIdx = 1;
  assert.equal(h.deckView.openSpeakerPicker({ mode: "single" }), true);
  assert.equal(h.deckView.isSpeakerPickerOpen(), true);

  // 后台拆分 #1 为 s1_a.wav + s1_b.wav，旧 s2.wav 移至索引 2（ordinal=3），结构版本升级为 struct-2
  const s1a = makeSeg(1, "speakers/Alice/s1_a.wav", "s1_a.wav");
  const s1b = makeSeg(2, "speakers/Alice/s1_b.wav", "s1_b.wav");
  const s2Moved = { ...s2, ordinal: 3 };
  const s3Moved = { ...s3, ordinal: 4 };
  h.sync.mergeServerDetail({
    ...h.state.detail,
    structure_revision: "struct-2",
    segments: [s1a, s1b, s2Moved, s3Moved],
    reviews: {},
  }, { keepSpeaker: true, preserveSelection: true });

  // 多选必须按 audio_rel 剔除已消失的 s1.wav、只保留移位后的 s2.wav（索引 2），绝不滑移到 s1_a/s1_b
  assert.deepEqual(h.state.selectedSegIndices, new Set([2]));
  assert.equal(h.state.lastAnchorSegIdx, 2);
  // 结构版本变化必须立即关闭打开中的选人弹窗并警告提示
  assert.equal(h.deckView.isSpeakerPickerOpen(), false);
  assert.ok(h.messages.some((m) => m.level === "warn" && /结构已在后台刷新/.test(m.message)));

  // 陈旧快照直接调用 reassignSegmentsToSpeaker 时必须拦截，不发改归请求
  const reassignEp = "POST /api/batches/A/segments/reassign";
  h.routes.set(reassignEp, () => assert.fail("陈旧选人快照不应发出改归请求"));
  const staleOk = await h.actions.reassignSegmentsToSpeaker([1], "Bob", {
    pickerSnapshot: {
      batchId: "A",
      structureRevision: "struct-1",
      targets: [{ ordinal: 1, audioRel: "speakers/Alice/s1.wav", identity: { audio_rel: "speakers/Alice/s1.wav", file_name: "s1.wav" } }],
    },
  });
  assert.equal(staleOk, false);
  assert.deepEqual(h.requests(reassignEp), []);
  assert.ok(h.messages.some((m) => m.level === "warn" && /已取消改归/.test(m.message)));

  // 种子导出请求体携带 expected_structure_revision，遇 409 review_conflict 时 warn 提示并自动刷新详情
  const seedExportEp = "POST /api/batches/A/speakers/export-seeds";
  h.routes.set(seedExportEp, () => {
    throw Object.assign(new Error("结构冲突"), { status: 409, code: "review_conflict" });
  });
  h.routes.set("GET /api/batches/A", () => ({
    ...h.state.detail,
    structure_revision: "struct-3",
    review_revision: 5,
  }));
  await h.exportSelectedSeeds();
  assert.equal(h.requests(seedExportEp).length, 1);
  assert.equal(h.requests(seedExportEp)[0].expected_structure_revision, "struct-2");
  assert.equal(h.requests("GET /api/batches/A").length, 1);
  assert.equal(h.state.detail.structure_revision, "struct-3");
  assert.equal(h.state.seedExportBusy, false);
  assert.ok(h.messages.some((m) => m.level === "warn" && /导出种子已中止/.test(m.message)));
  document.body.children.findLast((el) => el.id === "rev-spk-picker")?.remove();
});

await check("冷审 P1 #5：选人弹窗 Tab 聚焦 Carol 按钮同步高亮，按 Enter 确认 Carol 而非旧高亮 Bob", async () => {
  const h = review();
  const speakers = [
    { speaker_label: "Alice", reviewable_count: 1 },
    { speaker_label: "Bob", reviewable_count: 1 },
    { speaker_label: "Carol", reviewable_count: 1 },
  ];
  const segs = [
    { ...h.state.detail.segments[0], ordinal: 1, speaker_label: "Alice" },
    { ...h.state.detail.segments[1], ordinal: 2, speaker_label: "Bob" },
    { ...h.state.detail.segments[2], ordinal: 3, speaker_label: "Carol" },
  ];
  h._applyBatchDetail({
    ...h.state.detail,
    structure_revision: "p1",
    speakers,
    segments: segs,
    reviews: {},
  }, { keepOrdinal: 1 });

  assert.equal(h.deckView.openSpeakerPicker({ mode: "single" }), true);
  const picker = document.body.children.findLast((el) => el.id === "rev-spk-picker");
  const listEl = picker.children.find((el) => el.id === "rev-spk-picker-list");
  const bobBtn = listEl.children.find((b) => b.dataset.targetSpeaker === "Bob");
  const carolBtn = listEl.children.find((b) => b.dataset.targetSpeaker === "Carol");
  assert.equal(bobBtn.classList.contains("is-highlighted"), true);
  assert.equal(carolBtn.classList.contains("is-highlighted"), false);

  // Tab 聚焦 Carol 按钮应同步 highlightedIdx 与 DOM 高亮
  await carolBtn.fire("focus");
  assert.equal(bobBtn.classList.contains("is-highlighted"), false);
  assert.equal(carolBtn.classList.contains("is-highlighted"), true);
  assert.equal(carolBtn.getAttribute("aria-selected"), "true");

  // 即便鼠标悬停回 Bob 导致 highlightedIdx 指向 Bob，在聚焦 Carol 按钮上按 Enter 仍必须改归给 Carol
  await bobBtn.fire("pointerenter");
  assert.equal(bobBtn.classList.contains("is-highlighted"), true);

  const reassignEp = "POST /api/batches/A/segments/reassign";
  h.routes.set(reassignEp, ({ target_speaker }) => ({
    op_id: "op-tab-carol",
    detail: {
      ...h.state.detail,
      structure_revision: "p2",
      segments: segs.map((s) => (s.ordinal === 1 ? { ...s, speaker_label: target_speaker } : s)),
    },
  }));
  await picker.fire("keydown", { key: "Enter", target: carolBtn });
  await tick();
  assert.equal(h.deckView.isSpeakerPickerOpen(), false);
  assert.equal(h.requests(reassignEp).length, 1);
  assert.equal(h.requests(reassignEp)[0].target_speaker, "Carol");
  picker.remove();
});

await check("冷审 P2 #1：锁定期间渲染的列表行带 draggable=true，锁定中拦截 dragstart、解锁后无需重渲即可直接拖拽", async () => {
  const h = review();
  h.state.detail.speakers = [
    { speaker_label: "Alice", reviewable_count: 2 },
    { speaker_label: "Bob", reviewable_count: 1 },
  ];

  // 模拟加载切批锁定期间渲染虚拟列表行
  h.state.batchSwitching = true;
  h._renderVirtualRows();
  const row0 = h.row(0);
  assert.equal(row0.getAttribute("draggable"), "true");
  assert.equal(row0.classList.contains("is-draggable"), true);

  // 锁定期间触发 dragstart 必须被阻止且不写入 dragReassign
  const transfer = {
    data: new Map(),
    effectAllowed: "",
    setData(k, v) { this.data.set(k, v); },
    getData(k) { return this.data.get(k) || ""; },
  };
  let preventedLocked = false;
  await h.viewport.fire("dragstart", {
    target: row0,
    dataTransfer: transfer,
    preventDefault() { preventedLocked = true; },
  });
  assert.equal(preventedLocked, true);
  assert.equal(h.state.dragReassign, null);

  // 解除锁定后不触发重渲染、直接拖拽同一行即可进入拖拽改归状态
  h.state.batchSwitching = false;
  let preventedUnlocked = false;
  await h.viewport.fire("dragstart", {
    target: row0,
    dataTransfer: transfer,
    preventDefault() { preventedUnlocked = true; },
  });
  assert.equal(preventedUnlocked, false);
  assert.deepEqual(h.state.dragReassign, {
    batchId: "A",
    ordinals: [1],
    allSameSpeaker: "Alice",
    structureRevision: null,
    targets: [{ ordinal: 1, audioRel: "1.wav", identity: { audio_rel: "1.wav", file_name: "1.wav" } }],
  });
  await h.viewport.fire("dragend", { target: row0 });
  assert.equal(h.state.dragReassign, null);
});

await check("P2-4：仅选 Vulkan 时安装摘要澄清审听免装范围，按需补装仅缺运行环境正常渲染，设置/提取提示无误导承诺", async () => {
  const prevBoot = app.store.bootstrap;
  const boot = {
    status: "needs_setup",
    inspection: { runtime_missing_mb: 2650 },
  };
  try {
    // 1) 默认兜底描述与 calcGroupsDownloadStats：仅选 Vulkan 跳过运行库并给出清晰适用范围提示
    const vulkanDefault = app.getAsrModels(boot).find((m) => m.id === "whisper_turbo_vulkan");
    assert.ok(vulkanDefault);
    assert.match(vulkanDefault.description, /审听台词识别免装.*2\.6\s*GB.*完整音视频提取仍需按需安装/);
    assert.doesNotMatch(vulkanDefault.description, /零\s*PyTorch\s*依赖（免装/);

    const vulkanOnly = app.calcGroupsDownloadStats(boot, ["stt"], { asrModels: ["whisper_turbo_vulkan"] });
    assert.equal(vulkanOnly.skipPythonRuntime, true);
    assert.equal(vulkanOnly.runtimeMb, 0);
    assert.equal(vulkanOnly.totalMb, 595);
    assert.match(vulkanOnly.pythonFreeHint, /仅用于审听台词识别与普通复核导出时免装 Python \/ PyTorch 运行库.*智能切拼.*多批次响度合并.*完整音视频提取.*按需/);

    const withDiarize = app.calcGroupsDownloadStats(boot, ["diarize", "stt"], { asrModels: ["whisper_turbo_vulkan"] });
    assert.equal(withDiarize.skipPythonRuntime, false);
    assert.equal(withDiarize.runtimeMb, 2650);
    assert.equal(withDiarize.pythonFreeHint, "");

    // 组件选择弹窗（手动补装模式）：仅选 Vulkan 展示免装范围说明，同时勾选声纹切人后隐藏
    app.store.bootstrap = boot;
    const manualVulkan = app.openInstallModal(null, {
      _restoreSelection: { groups: [], asr: ["whisper_turbo_vulkan"] },
    });
    assert.ok(manualVulkan);
    assert.match(manualVulkan.body.querySelector("#im-manual-mb").textContent, /595 MB/);
    const imPyFree = manualVulkan.body.querySelector("#im-python-free-note");
    assert.equal(imPyFree.classList.contains("is-hidden"), false);
    assert.match(imPyFree.textContent, /审听台词识别.*免装 Python \/ PyTorch 运行库.*完整音视频提取.*按需/);

    const manualMixed = app.openInstallModal(null, {
      _restoreSelection: { groups: ["diarize"], asr: ["whisper_turbo_vulkan"] },
    });
    assert.equal(manualMixed.body.querySelector("#im-python-free-note").classList.contains("is-hidden"), true);
    app.modal.close({ force: true });

    // 首次安装向导：切换到仅选 Vulkan 时摘要与提示区均澄清免装适用范围，测完恢复默认勾选
    const setup = harness();
    setup.ctx.store.bootstrap = boot;
    renderSetupGate(setup.root, setup.ctx);
    const featureList = setup.$("setup-feature-list");
    const fireChk = (cls, dataset, checked) => {
      const target = { checked, dataset, closest: (sel) => (sel === cls ? target : null) };
      return featureList.fire("change", { target });
    };
    try {
      await fireChk(".setup-group-chk", { groupKey: "diarize" }, false);
      await fireChk(".setup-asr-chk", { asrId: "whisper_turbo_vulkan" }, true);
      await fireChk(".setup-asr-chk", { asrId: "whisper_turbo" }, false);
      assert.match(setup.$("setup-est-pill").textContent, /595 MB/);
      assert.match(setup.$("setup-runtime-hint").textContent, /审听识别免装运行环境.*完整提取按需安装/);
      const setupNote = setup.$("setup-python-free-note");
      assert.equal(setupNote.classList.contains("is-hidden"), false);
      assert.match(setupNote.textContent, /仅用于审听台词识别与普通复核导出时免装 Python \/ PyTorch 运行库.*智能切拼.*多批次响度合并.*完整音视频提取.*按需/);
    } finally {
      await fireChk(".setup-group-chk", { groupKey: "diarize" }, true);
      await fireChk(".setup-group-chk", { groupKey: "target_extract" }, true);
      await fireChk(".setup-asr-chk", { asrId: "whisper_turbo" }, true);
      await fireChk(".setup-asr-chk", { asrId: "whisper_turbo_vulkan" }, false);
    }

    // 2) isDemandMode 仅缺 Python 运行环境（missing_components 为空）时正常渲染原因与运行环境行
    const demandReason = "Vulkan 引擎已就绪，完整音视频提取仍需安装 Python / PyTorch 运行环境";
    const demandHandle = app.openInstallModal({
      needs_install: true,
      missing_runtime: true,
      runtime_download_mb: 2650,
      missing_components: [],
      component_keys: [],
      total_download_mb: 2650,
      reason: demandReason,
    });
    assert.ok(demandHandle);
    const demandDom = new ReviewMarkup();
    demandDom.innerHTML = demandHandle.body.innerHTML;
    assert.equal(demandDom.querySelector(".install-modal-reason")?.textContent, demandReason);
    const demandRows = demandDom.querySelectorAll(".install-comp-row");
    assert.equal(demandRows.length, 1);
    assert.match(demandHandle.body.innerHTML, /Python \/ PyTorch 运行环境/);
    assert.match(demandHandle.body.innerHTML, /2650 MB/);
    assert.match(demandHandle.body.innerHTML, /预计下载约 2650 MB/);

    // 缺少体积字段时也不显示空白卡片或 0 MB
    const demandMinimal = app.openInstallModal({
      needs_install: true,
      missing_runtime: true,
      missing_components: [],
      reason: "Vulkan 引擎已就绪，仅缺 Python 运行环境",
    });
    assert.match(demandMinimal.body.innerHTML, /install-comp-list/);
    assert.match(demandMinimal.body.innerHTML, /Python \/ PyTorch 运行环境/);
    assert.doesNotMatch(demandMinimal.body.innerHTML, /\b0 MB\b/);
    app.modal.close({ force: true });

    // 3) settings.js 与 extract.js 选中 Vulkan 时的提示明确限定免装范围，不含误导性全局免装承诺
    const readyVulkanBoot = {
      inspection: {
        asr_models: [
          {
            id: "whisper_turbo_vulkan",
            engine: "whisper_vulkan",
            label: "Whisper large-v3-turbo（A卡/核显 Vulkan）",
            ready: true,
            requires_python: false,
          },
        ],
      },
    };
    const settingsH = harness();
    settingsH.ctx.store.bootstrap = readyVulkanBoot;
    Object.assign(settingsH.ctx.store.settings, { asr_model: "whisper_turbo_vulkan" });
    initSettingsView(settingsH.root, settingsH.ctx);
    const settingsHint = settingsH.$("set-paraformer-lang-hint");
    assert.equal(settingsHint.classList.contains("is-hidden"), false);
    assert.match(settingsHint.textContent, /审听台词识别零 PyTorch 依赖.*完整音视频提取仍需 Python 运行环境/);
    assert.doesNotMatch(settingsHint.textContent, /全局免装|免装\s*2\.6\s*GB/);

    const extractH = harness();
    extractH.ctx.store.bootstrap = readyVulkanBoot;
    Object.assign(extractH.ctx.store.settings, { use_stt: true, asr_model: "whisper_turbo_vulkan" });
    initExtractView(extractH.root, extractH.ctx);
    const extractHint = extractH.$("ext-paraformer-hint");
    assert.equal(extractHint.classList.contains("is-hidden"), false);
    assert.match(extractHint.textContent, /提取页运行完整切句\/提取流水线仍需 Python 运行环境/);
    assert.doesNotMatch(extractHint.textContent, /零\s*PyTorch|免装|全局免装/);
  } finally {
    app.modal.close({ force: true });
    app.store.bootstrap = prevBoot;
  }
});

await check("自定义人声分离模型：默认设置、模型回退、overlap 判定与已装下拉项渲染", async () => {
  assert.equal(app.DEFAULT_SETTINGS.vocal_separator_model, "uvr_hp2");
  assert.equal(app.DEFAULT_SETTINGS.vocal_separator_path, "");
  assert.equal(app.DEFAULT_SETTINGS.vocal_separator_config_path, "");
  assert.equal(app.DEFAULT_SETTINGS.vocal_separator_overlap, 2);
  assert.equal(app.store.settings.vocal_separator_model, "uvr_hp2");
  assert.equal(app.store.settings.vocal_separator_overlap, 2);

  // 无扫描信息时返回兜底 3 模型并默认回退 uvr_hp2
  const fallbackModels = app.getVocalSeparatorModels(null);
  assert.deepEqual(
    fallbackModels.map((m) => [m.id, m.removable, m.supports_overlap, m.estimate_mb]),
    [
      ["uvr_hp2", false, false, 65],
      ["bs_roformer_resurrection", true, true, 196],
      ["mel_band_roformer_kim", true, true, 871],
    ]
  );
  assert.equal(app.resolveEffectiveVocalSeparatorModel("bs_roformer_resurrection", null), "uvr_hp2");
  assert.equal(app.resolveEffectiveVocalSeparatorModel("custom", null), "custom");
  assert.equal(app.vocalSeparatorSupportsOverlap("uvr_hp2", null), false);
  assert.equal(app.vocalSeparatorSupportsOverlap("bs_roformer_resurrection", null), true);
  assert.equal(app.vocalSeparatorSupportsOverlap("mel_band_roformer_kim", null), true);
  assert.equal(app.vocalSeparatorSupportsOverlap("custom", null), true);

  // 部分已装（HP2 + BS-Roformer 就绪，MelBand 未装）
  const partialBoot = {
    inspection: {
      vocal_separator_models: [
        { id: "uvr_hp2", ready: true, removable: false, supports_overlap: false, estimate_mb: 65, missing_keys: [], missing_mb: 0 },
        { id: "bs_roformer_resurrection", ready: true, removable: true, supports_overlap: true, estimate_mb: 196, missing_keys: [], missing_mb: 0 },
        { id: "mel_band_roformer_kim", ready: false, removable: true, supports_overlap: true, estimate_mb: 871, missing_keys: ["mel_band_roformer_kim"], missing_mb: 871 },
      ],
    },
  };
  assert.equal(app.resolveEffectiveVocalSeparatorModel("bs_roformer_resurrection", partialBoot), "bs_roformer_resurrection");
  assert.equal(app.resolveEffectiveVocalSeparatorModel("mel_band_roformer_kim", partialBoot), "uvr_hp2");
  assert.equal(app.resolveEffectiveVocalSeparatorModel("custom", partialBoot), "custom");

  const partialHtml = app.renderInstalledVocalSeparatorOptionsHtml("bs_roformer_resurrection", partialBoot);
  assert.match(partialHtml, /value="uvr_hp2"/);
  assert.match(partialHtml, /value="bs_roformer_resurrection"[^>]*selected/);
  assert.doesNotMatch(partialHtml, /value="mel_band_roformer_kim"/);
  assert.match(partialHtml, /<option value="custom"[^>]*>自定义本地模型…<\/option>$/);

  // HP2 未就绪但 BS-Roformer 已就绪时回退首个已就绪模型
  const roformerOnlyBoot = {
    inspection: {
      vocal_separator_models: [
        { id: "uvr_hp2", ready: false, removable: false, supports_overlap: false, estimate_mb: 65 },
        { id: "bs_roformer_resurrection", ready: true, removable: true, supports_overlap: true, estimate_mb: 196 },
        { id: "mel_band_roformer_kim", ready: false, removable: true, supports_overlap: true, estimate_mb: 871 },
      ],
    },
  };
  assert.equal(app.resolveEffectiveVocalSeparatorModel("mel_band_roformer_kim", roformerOnlyBoot), "bs_roformer_resurrection");

  // 零模型扫描仍保留 uvr_hp2 占位与末尾自定义项
  const zeroModelBoot = {
    inspection: {
      vocal_separator_models: [
        { id: "uvr_hp2", ready: false, removable: false, supports_overlap: false, estimate_mb: 65 },
        { id: "bs_roformer_resurrection", ready: false, removable: true, supports_overlap: true, estimate_mb: 196 },
        { id: "mel_band_roformer_kim", ready: false, removable: true, supports_overlap: true, estimate_mb: 871 },
      ],
    },
  };
  assert.equal(app.resolveEffectiveVocalSeparatorModel("uvr_hp2", zeroModelBoot), "uvr_hp2");
  const zeroHtml = app.renderInstalledVocalSeparatorOptionsHtml("uvr_hp2", zeroModelBoot);
  assert.match(zeroHtml, /value="uvr_hp2"[^>]*selected/);
  assert.match(zeroHtml, /未安装，提取时按需下载/);
  assert.match(zeroHtml, /<option value="custom"[^>]*>自定义本地模型…<\/option>$/);

  // 提取页专用辅助函数：保留未下载的官方预设，不静默回退 uvr_hp2，并渲染全部官方预设及体积提示
  assert.equal(app.normalizeExtractVocalSeparatorModel("bs_roformer_resurrection", null), "bs_roformer_resurrection");
  assert.equal(app.normalizeExtractVocalSeparatorModel("mel_band_roformer_kim", partialBoot), "mel_band_roformer_kim");
  assert.equal(app.normalizeExtractVocalSeparatorModel("custom", partialBoot), "custom");
  assert.equal(app.normalizeExtractVocalSeparatorModel("", partialBoot), "uvr_hp2");
  assert.equal(app.normalizeExtractVocalSeparatorModel("unknown_preset", roformerOnlyBoot), "bs_roformer_resurrection");

  const extractHtml = app.renderExtractVocalSeparatorOptionsHtml("mel_band_roformer_kim", partialBoot);
  assert.match(extractHtml, /<option value="uvr_hp2">UVR5 HP2（默认 \/ 极速）<\/option>/);
  assert.match(extractHtml, /<option value="bs_roformer_resurrection">BS-Roformer-Resurrection（强 BGM 推荐）<\/option>/);
  assert.match(
    extractHtml,
    /<option value="mel_band_roformer_kim" selected>MelBandRoformer Kim Vocal 2（高保真）（未下载 · 约 871 MB）<\/option>/
  );
  assert.match(extractHtml, /<option value="custom">自定义本地模型…<\/option>$/);
});

await check("自定义人声分离模型：独立勾选 Roformer 体积统计、安装提交与卸载回退", async () => {
  const prevBoot = app.store.bootstrap;
  const prevSettings = { ...app.store.settings };
  const prevViewsReady = app.store.viewsReady;
  const prevActiveView = app.store.activeView;
  const origPost = app.api.post;
  const origGet = app.api.get;

  const makeBoot = ({ bsReady = false, kimReady = false, runtimeMissingMb = 0, withCompRows = true } = {}) => ({
    status: "ready",
    install_root: "D:/VE",
    inspection: {
      runtime_missing_mb: runtimeMissingMb,
      feature_groups: [
        { key: "diarize", label: "声纹切人", ready: true, component_keys: ["uvr_model"], missing_keys: [], own_missing_mb: 0 },
        { key: "target_extract", label: "提取人物", ready: true, component_keys: [], missing_keys: [], own_missing_mb: 0 },
        { key: "stt", label: "STT", ready: true, component_keys: ["whisper_cache"], missing_keys: [], own_missing_mb: 0 },
      ],
      asr_models: [
        { id: "whisper_turbo", engine: "whisper", label: "Whisper Turbo", ready: true, default: true, component_keys: ["whisper_cache"], own_component_keys: ["whisper_cache"], missing_keys: [], estimate_mb: 1550, missing_mb: 0 },
      ],
      vocal_separator_models: [
        { id: "uvr_hp2", engine: "uvr_vr", label: "UVR5 HP2（默认 / 极速）", component_keys: ["uvr_model"], own_component_keys: ["uvr_model"], estimate_mb: 65, default: true, removable: false, supports_overlap: false, ready: true, missing_keys: [], missing_mb: 0 },
        { id: "bs_roformer_resurrection", engine: "bs_roformer", label: "BS-Roformer-Resurrection（强 BGM 推荐）", component_keys: ["bs_roformer_resurrection"], own_component_keys: ["bs_roformer_resurrection"], estimate_mb: 196, default: false, removable: true, supports_overlap: true, ready: bsReady, missing_keys: bsReady ? [] : ["bs_roformer_resurrection"], missing_mb: bsReady ? 0 : 196 },
        { id: "mel_band_roformer_kim", engine: "mel_band_roformer", label: "MelBandRoformer Kim Vocal 2（高保真）", component_keys: ["mel_band_roformer_kim"], own_component_keys: ["mel_band_roformer_kim"], estimate_mb: 871, default: false, removable: true, supports_overlap: true, ready: kimReady, missing_keys: kimReady ? [] : ["mel_band_roformer_kim"], missing_mb: kimReady ? 0 : 871 },
      ],
      component_rows: withCompRows
        ? [
            { key: "uvr_model", ready: true, download_mb: 65 },
            { key: "bs_roformer_resurrection", ready: bsReady, download_mb: 196 },
            { key: "mel_band_roformer_kim", ready: kimReady, download_mb: 871 },
          ]
        : [],
    },
  });

  try {
    // 1) calcGroupsDownloadStats：单独勾选可选 Roformer（有/无 component_rows 均不重复计费）
    for (const withCompRows of [true, false]) {
      const boot = makeBoot({ bsReady: false, kimReady: false, runtimeMissingMb: 0, withCompRows });
      const bsStats = app.calcGroupsDownloadStats(boot, [], { vocalSeparatorModels: ["bs_roformer_resurrection"] });
      assert.equal(bsStats.hasSelection, true);
      assert.equal(bsStats.allReady, false);
      assert.equal(bsStats.compMb, 196);
      assert.equal(bsStats.runtimeMb, 0);
      assert.equal(bsStats.totalMb, 196);
      assert.equal(bsStats.skipPythonRuntime, false);
      assert.deepEqual(bsStats.missingCompKeys, ["bs_roformer_resurrection"]);

      const bothStats = app.calcGroupsDownloadStats(boot, [], {
        vocalSeparatorModels: ["bs_roformer_resurrection", "mel_band_roformer_kim"],
      });
      assert.equal(bothStats.totalMb, 1067);
      assert.deepEqual(bothStats.missingCompKeys, ["bs_roformer_resurrection", "mel_band_roformer_kim"]);
    }

    // 缺少运行环境时，Roformer 计入运行库且不跳过 Python
    const needRtStats = app.calcGroupsDownloadStats(
      makeBoot({ bsReady: false, runtimeMissingMb: 2650 }),
      [],
      { vocalSeparatorModels: ["bs_roformer_resurrection"] }
    );
    assert.equal(needRtStats.skipPythonRuntime, false);
    assert.equal(needRtStats.runtimeMb, 2650);
    assert.equal(needRtStats.totalMb, 2846);

    // 2) openInstallModal：仅展示 removable 可选 Roformer，独立勾选可触发 /api/bootstrap/install
    const posted = [];
    app.api.post = async (path, body) => {
      posted.push({ path, body });
      if (path === "/api/bootstrap/install") return { started: true };
      if (path === "/api/bootstrap/remove-vocal-separator") {
        const afterRemove = makeBoot({ bsReady: false, kimReady: false });
        return { freed_mb: 196, inspection: afterRemove.inspection };
      }
      return unexpectedRequest(path);
    };
    app.api.get = async (path) => {
      if (path === "/api/bootstrap/state") {
        const afterRemove = makeBoot({ bsReady: false, kimReady: false });
        return { ...afterRemove, settings: { ...app.store.settings, vocal_separator_model: "uvr_hp2" } };
      }
      return unexpectedRequest(path);
    };

    app.store.viewsReady = true;
    app.store.activeView = "extract";
    app.store.bootstrap = makeBoot({ bsReady: false, kimReady: false });
    const installHandle = app.openInstallModal(null);
    assert.ok(installHandle);
    const modalHtml = installHandle.body.innerHTML;
    const vocalSectionStart = modalHtml.indexOf('id="im-vocal-sep-section"');
    const asrSectionStart = modalHtml.indexOf('id="im-asr-list"');
    assert.ok(vocalSectionStart >= 0 && asrSectionStart > vocalSectionStart, "弹窗 HTML 缺少可选人声分离模型分区");
    const vocalSectionHtml = modalHtml.slice(vocalSectionStart, asrSectionStart);
    assert.match(vocalSectionHtml, /id="im-vocal-sep-list"/);
    assert.match(vocalSectionHtml, /data-vocal-sep-id="bs_roformer_resurrection"/);
    assert.match(vocalSectionHtml, /data-vocal-sep-id="mel_band_roformer_kim"/);
    assert.doesNotMatch(vocalSectionHtml, /uvr_hp2/);

    const modalDom = new ReviewMarkup();
    modalDom.innerHTML = modalHtml;
    const vocalSectionDom = modalDom.querySelector("#im-vocal-sep-section");
    const vocalListDom = modalDom.querySelector("#im-vocal-sep-list");
    assert.ok(vocalSectionDom && vocalListDom, "弹窗缺少可选人声分离模型分区");
    assert.deepEqual(
      vocalListDom.querySelectorAll(".im-vocal-sep-chk").map((el) => el.getAttribute("data-vocal-sep-id")),
      ["bs_roformer_resurrection", "mel_band_roformer_kim"]
    );
    assert.equal(vocalSectionDom.querySelector('[data-vocal-sep-id="uvr_hp2"]'), null);

    const vocalList = installHandle.body.querySelector("#im-vocal-sep-list");
    const bsChk = { checked: true, disabled: false, dataset: { vocalSepId: "bs_roformer_resurrection" }, closest: (s) => (s === ".im-vocal-sep-chk" ? bsChk : null) };
    await vocalList.fire("change", { target: bsChk });
    assert.match(installHandle.body.querySelector("#im-manual-mb").textContent, /196 MB/);
    assert.equal(installHandle.footer.querySelector("#im-install-btn").disabled, false);

    const realInstallBtn = installHandle.footer.children.find((b) => b.id === "im-install-btn");
    assert.ok(realInstallBtn);
    await realInstallBtn.fire("click");
    await tick();
    const installCall = posted.find((c) => c.path === "/api/bootstrap/install");
    assert.ok(installCall, "独立勾选可选 Roformer 后应允许提交安装");
    assert.deepEqual(installCall.body.vocal_separator_models, ["bs_roformer_resurrection"]);
    assert.deepEqual(installCall.body.component_keys, ["bs_roformer_resurrection"]);
    assert.deepEqual(installCall.body.selected_groups, []);
    assert.deepEqual(installCall.body.asr_models, []);
    app.modal.close({ force: true });

    // 3) 卸载已安装的可选 Roformer 模型：调 /api/bootstrap/remove-vocal-separator 并回退全局默认模型至 uvr_hp2
    app.store.bootstrap = makeBoot({ bsReady: true, kimReady: false });
    app.store.settings = { ...app.store.settings, vocal_separator_model: "bs_roformer_resurrection" };
    const removeHandle = app.openInstallModal(null);
    assert.match(removeHandle.body.innerHTML, /data-remove-vocal-sep="bs_roformer_resurrection"/);
    const rmBtnMock = {
      disabled: false,
      dataset: { removeVocalSep: "bs_roformer_resurrection" },
      closest: (s) => (s === "[data-remove-vocal-sep]" ? rmBtnMock : null),
    };
    await removeHandle.body.querySelector("#im-vocal-sep-list").fire("click", { target: rmBtnMock });
    const confirmDialog = document.getElementById("modal-root").children.at(-1);
    const confirmFooter = confirmDialog?.children.find((c) => c.className === "modal-footer");
    const confirmBtn = confirmFooter?.children.find((b) => b.id === "im-rm-confirm");
    assert.ok(confirmBtn, "删除可选人声分离模型应弹出二次确认框");
    await confirmBtn.fire("click");
    await tick();
    const rmCall = posted.find((c) => c.path === "/api/bootstrap/remove-vocal-separator");
    assert.deepEqual(rmCall?.body, { model_id: "bs_roformer_resurrection" });
    assert.equal(app.store.settings.vocal_separator_model, "uvr_hp2");
  } finally {
    app.modal.close({ force: true });
    app.api.post = origPost;
    app.api.get = origGet;
    app.store.bootstrap = prevBoot;
    app.store.settings = prevSettings;
    app.store.viewsReady = prevViewsReady;
    app.store.activeView = prevActiveView;
  }
});

await check("自定义人声分离模型：设置页保存与选文件、提取页全预设按需下载、纯转写可见及临时覆盖不污染全局设置", async () => {
  const readyBoot = {
    inspection: {
      asr_models: [
        { id: "whisper_turbo", engine: "whisper", label: "Whisper Turbo", ready: true, default: true },
      ],
      vocal_separator_models: [
        { id: "uvr_hp2", engine: "uvr_vr", label: "UVR5 HP2（默认 / 极速）", ready: true, default: true, removable: false, supports_overlap: false, estimate_mb: 65 },
        { id: "bs_roformer_resurrection", engine: "bs_roformer", label: "BS-Roformer-Resurrection（强 BGM 推荐）", ready: true, default: false, removable: true, supports_overlap: true, estimate_mb: 196 },
        { id: "mel_band_roformer_kim", engine: "mel_band_roformer", label: "MelBandRoformer Kim Vocal 2（高保真）", ready: false, default: false, removable: true, supports_overlap: true, estimate_mb: 871 },
      ],
    },
  };

  // 1) 设置页：联动显隐、文件选择器 kind: vocal_model / yaml、以及输入中防 SSE 覆盖
  const sh = settingsWithPendingWrites({
    vocal_separator_model: "uvr_hp2",
    vocal_separator_path: "",
    vocal_separator_config_path: "",
    vocal_separator_overlap: 2,
  });
  sh.ctx.store.bootstrap = readyBoot;
  sh.ctx.bus.emit("bootstrap:updated", readyBoot);

  assert.equal(sh.$("set-vocal-sep-overlap-row").classList.contains("is-hidden"), true);
  assert.equal(sh.$("set-vocal-sep-custom-wrap").classList.contains("is-hidden"), true);
  assert.equal(sh.$("set-vocal-sep-hint").classList.contains("is-hidden"), false);

  sh.$("set-vocal-sep-model").value = "bs_roformer_resurrection";
  await sh.$("set-vocal-sep-model").fire("change");
  await tick();
  sh.writes.at(-1).resolve();
  await tick();
  assert.equal(sh.ctx.store.settings.vocal_separator_model, "bs_roformer_resurrection");
  assert.equal(sh.$("set-vocal-sep-overlap-row").classList.contains("is-hidden"), false);
  assert.equal(sh.$("set-vocal-sep-custom-wrap").classList.contains("is-hidden"), true);
  assert.match(sh.$("set-vocal-sep-hint").textContent, /1\.5 GB/);

  sh.$("set-vocal-sep-overlap").value = "4";
  await sh.$("set-vocal-sep-overlap").fire("change");
  await tick();
  sh.writes.at(-1).resolve();
  await tick();
  assert.equal(sh.ctx.store.settings.vocal_separator_overlap, 4);

  sh.$("set-vocal-sep-model").value = "custom";
  await sh.$("set-vocal-sep-model").fire("change");
  await tick();
  sh.writes.at(-1).resolve();
  await tick();
  assert.equal(sh.$("set-vocal-sep-overlap-row").classList.contains("is-hidden"), false);
  assert.equal(sh.$("set-vocal-sep-custom-wrap").classList.contains("is-hidden"), false);

  sh.routes.set("POST /api/dialog/pick-files", ({ kind }) => {
    if (kind === "vocal_model") return ["D:/models/custom_roformer.ckpt"];
    if (kind === "yaml") return ["D:/models/custom_roformer.yaml"];
    return unexpectedRequest("pick-files:" + kind);
  });
  const pickWeightTask = sh.$("set-vocal-sep-pick-path").fire("click");
  await tick();
  sh.writes.at(-1).resolve();
  await pickWeightTask;
  const pickCfgTask = sh.$("set-vocal-sep-pick-config").fire("click");
  await tick();
  sh.writes.at(-1).resolve();
  await pickCfgTask;
  assert.deepEqual(
    sh.requests("POST /api/dialog/pick-files").map((r) => ({ kind: r.kind, multiple: r.multiple })),
    [
      { kind: "vocal_model", multiple: false },
      { kind: "yaml", multiple: false },
    ]
  );
  assert.equal(sh.ctx.store.settings.vocal_separator_path, "D:/models/custom_roformer.ckpt");
  assert.equal(sh.ctx.store.settings.vocal_separator_config_path, "D:/models/custom_roformer.yaml");

  // 手动输入期间（未失焦/未提交）收到外部 settings:change 不覆盖用户输入草稿
  const pathInput = sh.$("set-vocal-sep-path");
  pathInput.value = "D:/models/typing_draft.pth";
  await pathInput.fire("input");
  sh.ctx.bus.emit("settings:change", sh.ctx.store.settings);
  assert.equal(pathInput.value, "D:/models/typing_draft.pth");
  const enterSave = pathInput.fire("keydown", { key: "Enter" });
  await tick();
  sh.writes.at(-1).resolve();
  await enterSave;
  await tick();
  assert.equal(sh.ctx.store.settings.vocal_separator_path, "D:/models/typing_draft.pth");

  // 2) 提取页：纯转写模式保持可见可用、作用范围文案准确、单字段 dirty 保护、选文件以及临时覆盖不修改全局 store.settings
  const eh = harness();
  let settingsWriteCount = 0;
  eh.ctx.updateSettings = async (patch) => {
    settingsWriteCount += 1;
    Object.assign(eh.ctx.store.settings, patch);
    return eh.ctx.store.settings;
  };
  eh.ctx.store.bootstrap = readyBoot;
  Object.assign(eh.ctx.store.settings, {
    use_diarization: true,
    use_stt: true,
    vocal_separator_model: "uvr_hp2",
    vocal_separator_path: "",
    vocal_separator_config_path: "",
    vocal_separator_overlap: 2,
  });
  eh.routes.set("POST /api/jobs/start", () => ({ id: "job-vs-1" }));
  eh.routes.set("POST /api/dialog/pick-files", ({ kind }) => {
    if (kind === "vocal_model") return ["E:/weights/local_bs.safetensors"];
    if (kind === "yaml") return ["E:/weights/local_bs.yaml"];
    return unexpectedRequest("extract pick-files:" + kind);
  });

  const extractView = initExtractView(eh.root, eh.ctx);
  assert.match(eh.root.innerHTML, /仅当前提取页生效（不改全局设置）/);
  assert.doesNotMatch(eh.root.innerHTML, /仅本次生效/);
  assert.equal(eh.$("ext-vocal-sep-subpanel").classList.contains("is-hidden"), false);
  assert.equal(eh.$("opt-vocal-sep-overlap-row").classList.contains("is-hidden"), true);
  assert.equal(eh.$("ext-custom-vocal-sep-row").classList.contains("is-hidden"), true);

  // 纯转写模式 (use_diarization=false && use_stt=true) 保持人声分离面板可见可用，并如实提示可选去伴奏
  eh.$("opt-diarize").checked = false;
  await eh.$("opt-diarize").fire("change");
  assert.equal(eh.$("ext-vocal-sep-subpanel").classList.contains("is-hidden"), false);
  assert.equal(eh.$("opt-vocal-sep-model").disabled, false);
  assert.equal(eh.$("opt-vocal-sep-manage-btn").disabled, false);
  assert.match(eh.$("ext-pipeline-hint").textContent, /纯转写（可选去伴奏）/);
  assert.doesNotMatch(eh.$("ext-pipeline-hint").textContent, /跳过人声分离/);
  assert.equal(eh.$("ext-vocal-sep-hint").classList.contains("is-hidden"), false);
  assert.match(eh.$("ext-vocal-sep-hint").textContent, /可选（已装时先去伴奏再识别，未装自动跳过）/);

  // 切回仅人声分离与切句 (use_diarization=false && use_stt=false) 仍保持人声分离面板可用
  eh.$("opt-stt").checked = false;
  await eh.$("opt-stt").fire("change");
  assert.equal(eh.$("ext-vocal-sep-subpanel").classList.contains("is-hidden"), false);
  assert.equal(eh.$("opt-vocal-sep-model").disabled, false);

  // 恢复常规模式并清零设置写入计数，随后在提取页临时覆盖人声分离模型
  eh.$("opt-diarize").checked = true;
  await eh.$("opt-diarize").fire("change");
  eh.$("opt-stt").checked = true;
  await eh.$("opt-stt").fire("change");
  settingsWriteCount = 0;

  eh.$("opt-vocal-sep-model").value = "custom";
  await eh.$("opt-vocal-sep-model").fire("change");
  assert.equal(settingsWriteCount, 0);
  assert.equal(eh.ctx.store.settings.vocal_separator_model, "uvr_hp2");
  assert.equal(eh.$("opt-vocal-sep-overlap-row").classList.contains("is-hidden"), false);
  assert.equal(eh.$("ext-custom-vocal-sep-row").classList.contains("is-hidden"), false);

  // 单字段 dirty 检测：全局变更 vocal_separator_model + vocal_separator_overlap 时，保留提取页手动改过的模型，同时同步未改过的 overlap
  eh.ctx.bus.emit("settings:change", {
    ...eh.ctx.store.settings,
    vocal_separator_model: "bs_roformer_resurrection",
    vocal_separator_overlap: 4,
  });
  assert.equal(extractView.state.options.vocal_separator_model, "custom");
  assert.equal(extractView.state.options.vocal_separator_overlap, 4);

  // 自定义模式下权重路径为空时拦截启动（含纯转写模式与常规模式）
  await extractView.handleNativeDrop(["C:/media/demo.mkv"], { zone: "targets" });
  eh.$("opt-diarize").checked = false;
  await eh.$("opt-diarize").fire("change");
  await eh.$("btn-start-job").fire("click");
  assert.equal(eh.requests("POST /api/jobs/start").length, 0);
  eh.$("opt-diarize").checked = true;
  await eh.$("opt-diarize").fire("change");
  await eh.$("btn-start-job").fire("click");
  assert.equal(eh.requests("POST /api/jobs/start").length, 0);
  settingsWriteCount = 0;

  // 通过文件选择器填入权重与 yaml，启动任务提交 4 个字段且不修改全局 store.settings
  await eh.$("btn-pick-vocal-sep-path").fire("click");
  await eh.$("btn-pick-vocal-sep-config").fire("click");
  assert.deepEqual(
    eh.requests("POST /api/dialog/pick-files").map((r) => r.kind),
    ["vocal_model", "yaml"]
  );
  assert.equal(settingsWriteCount, 0);
  assert.equal(eh.ctx.store.settings.vocal_separator_path, "");
  assert.equal(eh.ctx.store.settings.vocal_separator_config_path, "");

  await eh.$("btn-start-job").fire("click");
  const [customJob] = eh.requests("POST /api/jobs/start");
  assert.ok(customJob);
  assert.equal(customJob.options.vocal_separator_model, "custom");
  assert.equal(customJob.options.vocal_separator_path, "E:/weights/local_bs.safetensors");
  assert.equal(customJob.options.vocal_separator_config_path, "E:/weights/local_bs.yaml");
  assert.equal(customJob.options.vocal_separator_overlap, 4);
  assert.equal(eh.ctx.store.settings.vocal_separator_model, "uvr_hp2");

  // 切回官方 Roformer 后再次启动，自定义路径不随官方模型透传
  eh.ctx.bus.emit("job_complete", { batch_id: "B1", accepted_count: 1, rows: [] });
  eh.$("opt-vocal-sep-model").value = "bs_roformer_resurrection";
  await eh.$("opt-vocal-sep-model").fire("change");
  await eh.$("btn-start-job").fire("click");
  const officialJob = eh.requests("POST /api/jobs/start")[1];
  assert.ok(officialJob);
  assert.equal(officialJob.options.vocal_separator_model, "bs_roformer_resurrection");
  assert.equal(officialJob.options.vocal_separator_path, "");
  assert.equal(officialJob.options.vocal_separator_config_path, "");
  assert.equal(officialJob.options.vocal_separator_overlap, 4);

  // 3) 提取页在仅装 HP2 时仍展示全部官方预设（含未下载项），显式选中未下载 Roformer 后透传给后端并触发按需安装弹窗
  const hp2OnlyBoot = {
    inspection: {
      asr_models: [
        { id: "whisper_turbo", engine: "whisper", label: "Whisper Turbo", ready: true, default: true },
      ],
      vocal_separator_models: [
        { id: "uvr_hp2", engine: "uvr_vr", label: "UVR5 HP2（默认 / 极速）", ready: true, default: true, removable: false, supports_overlap: false, estimate_mb: 65, missing_keys: [], missing_mb: 0 },
        { id: "bs_roformer_resurrection", engine: "bs_roformer", label: "BS-Roformer-Resurrection（强 BGM 推荐）", ready: false, default: false, removable: true, supports_overlap: true, estimate_mb: 196, missing_keys: ["bs_roformer_resurrection"], missing_mb: 196 },
        { id: "mel_band_roformer_kim", engine: "mel_band_roformer", label: "MelBandRoformer Kim Vocal 2（高保真）", ready: false, default: false, removable: true, supports_overlap: true, estimate_mb: 871, missing_keys: ["mel_band_roformer_kim"], missing_mb: 871 },
      ],
    },
  };
  const demandH = harness();
  demandH.ctx.store.bootstrap = hp2OnlyBoot;
  Object.assign(demandH.ctx.store.settings, {
    use_diarization: true,
    use_stt: true,
    vocal_separator_model: "uvr_hp2",
    vocal_separator_path: "",
    vocal_separator_config_path: "",
    vocal_separator_overlap: 2,
  });
  const demandModalCalls = [];
  const origOpenInstallModal = demandH.ctx.openInstallModal;
  demandH.ctx.openInstallModal = (spec, opts) => {
    const handle = origOpenInstallModal(spec, opts);
    demandModalCalls.push({ spec, opts, handle });
    return handle;
  };
  let demandStartCount = 0;
  demandH.routes.set("POST /api/jobs/start", () => {
    demandStartCount += 1;
    if (demandStartCount === 1) {
      return {
        started: false,
        needs_install: true,
        missing_runtime: false,
        runtime_download_mb: 0,
        missing_groups: ["人声分离模型"],
        missing_components: [
          { key: "bs_roformer_resurrection", label: "BS-Roformer-Resurrection（强 BGM 推荐）", download_mb: 196 },
        ],
        component_keys: ["bs_roformer_resurrection"],
        vocal_separator_models: ["bs_roformer_resurrection"],
        total_download_mb: 196,
        reason: "所选人声分离模型尚未下载",
      };
    }
    return { id: "job-vs-demand-ok" };
  });

  try {
    const demandView = initExtractView(demandH.root, demandH.ctx);
    const selectHtml = demandH.$("opt-vocal-sep-model").innerHTML;
    assert.match(selectHtml, /<option value="uvr_hp2" selected>UVR5 HP2（默认 \/ 极速）<\/option>/);
    assert.match(selectHtml, /<option value="bs_roformer_resurrection">BS-Roformer-Resurrection（强 BGM 推荐）（未下载 · 约 196 MB）<\/option>/);
    assert.match(selectHtml, /<option value="mel_band_roformer_kim">MelBandRoformer Kim Vocal 2（高保真）（未下载 · 约 871 MB）<\/option>/);
    assert.match(selectHtml, /<option value="custom">自定义本地模型…<\/option>$/);

    demandH.$("opt-vocal-sep-model").value = "bs_roformer_resurrection";
    await demandH.$("opt-vocal-sep-model").fire("change");
    assert.equal(demandView.state.options.vocal_separator_model, "bs_roformer_resurrection");
    assert.equal(demandH.$("opt-vocal-sep-model").value, "bs_roformer_resurrection");
    assert.equal(demandH.$("opt-vocal-sep-overlap-row").classList.contains("is-hidden"), false);
    assert.equal(demandH.$("ext-vocal-sep-hint").classList.contains("is-hidden"), false);
    assert.match(demandH.$("ext-vocal-sep-hint").textContent, /尚未下载.*196 MB/);

    await demandView.handleNativeDrop(["C:/media/bgm_heavy.mkv"], { zone: "targets" });
    await demandH.$("btn-start-job").fire("click");
    const firstStartReq = demandH.requests("POST /api/jobs/start")[0];
    assert.ok(firstStartReq);
    assert.equal(firstStartReq.options.vocal_separator_model, "bs_roformer_resurrection");
    assert.equal(demandModalCalls.length, 1);
    assert.equal(demandModalCalls[0].spec.needs_install, true);
    assert.ok(demandModalCalls[0].handle);
    assert.match(demandModalCalls[0].handle.body.innerHTML, /BS-Roformer-Resurrection/);
    assert.match(demandModalCalls[0].handle.body.innerHTML, /196 MB/);
    assert.equal(demandView.state.job.running, false);

    // 模拟按需下载完成并刷新 bootstrap，随后自动续启提取仍保持 bs_roformer_resurrection
    app.modal.close({ force: true });
    const installedBoot = {
      inspection: {
        ...hp2OnlyBoot.inspection,
        vocal_separator_models: hp2OnlyBoot.inspection.vocal_separator_models.map((m) =>
          m.id === "bs_roformer_resurrection" ? { ...m, ready: true, missing_keys: [], missing_mb: 0 } : m
        ),
      },
    };
    demandH.ctx.store.bootstrap = installedBoot;
    demandH.ctx.bus.emit("bootstrap:updated", installedBoot);
    assert.equal(demandView.state.options.vocal_separator_model, "bs_roformer_resurrection");
    assert.match(
      demandH.$("opt-vocal-sep-model").innerHTML,
      /<option value="bs_roformer_resurrection" selected>BS-Roformer-Resurrection（强 BGM 推荐）<\/option>/
    );
    assert.doesNotMatch(demandH.$("ext-vocal-sep-hint").textContent, /尚未下载/);

    await demandModalCalls[0].opts.onInstalled();
    const secondStartReq = demandH.requests("POST /api/jobs/start")[1];
    assert.ok(secondStartReq);
    assert.equal(secondStartReq.options.vocal_separator_model, "bs_roformer_resurrection");
    assert.equal(demandView.state.job.running, true);
  } finally {
    app.modal.close({ force: true });
  }
});

console.log("前端回归检查通过，共 " + passed + " 项");
