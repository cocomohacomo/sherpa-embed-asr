
const $ = (id) => document.getElementById(id);
const HEADERS = {"X-WDS-Request": "1"};
const MAX_UPLOAD = 1024 * 1024 * 1024;
const CONTROL_IDS = {
  file_start: "file-start", file_pause: "file-pause", file_stop: "file-stop",
  file_cancel: "file-cancel", file_clear: "file-clear", file_relabel: "file-relabel",
  live_start: "live-start", live_pause: "live-pause", live_stop: "live-stop",
  live_clear: "live-clear", mictest: "mictest", engine_reload: "engine-reload",
  engine_diar: "engine-diar", engine_der: "engine-der", engine_vp: "engine-vp",
  dict_apply: "dict-apply", dict_clear: "dict-clear",
  enroll_file: "vp-enroll-file-btn", enroll_mic: "vp-enroll-mic-btn",
  enroll_cancel: "vp-enroll-cancel", quit: "quit"
};
let state = null, system = null, liveNext = 0, liveShown = false, liveFinal = null;
const views = {file: "turns", live: "turns"};
const textModes = {file: "normalized", live: "normalized"};  // 正文 / 原文
let fileResult = null, liveSegs = [], liveTurns = [], liveTurnStable = 0, liveRev = null;
let turnOptions = null, turnDefaults = null, turnGeneration = 0;
let quietSince = null, levelSince = null, selectedFile = null, closed = false;
let refreshTimer = null, liveAbort = null, refreshAbort = null;
let lastDictReady = null;
let selectedSeg = null;
let enrollBusy = false;
let enrollCancel = false;
let enrollRecorder = null;
let enrollStream = null;
let pendingSegs = [];
let fileCleared = false;
let liveCleared = false;
let liveSnap = {state: "idle", paused: false};
let toastTimer = null;
let eventsOpen = false;

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key === "class") node.className = value; else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}
function fmtSec(value) {
  if (value === null || value === undefined) return "–";
  return Number(value).toFixed(1) + " 秒";
}
function fmtBytes(value) {
  if (!value && value !== 0) return "–";
  return (value / 1024 ** 3).toFixed(1) + " GB";
}
function clock(seconds) {
  const s = Math.max(0, seconds || 0);
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), r = (s % 60).toFixed(1).padStart(4, "0");
  return (h ? h + ":" : "") + String(m).padStart(2, "0") + ":" + r;
}
async function api(path, options) {
  const response = await fetch(path, options);
  let data = {};
  try { data = await response.json(); } catch (e) { data = {}; }
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function post(path, body) {
  return api(path, {method: "POST", headers: {...HEADERS, "Content-Type": "application/json"},
    body: JSON.stringify(body || {})});
}
function showError(error) {
  const box = $("toast");
  box.textContent = error.message || String(error);
  box.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.add("hidden"), 8000);
}

function showTab(name) {
  document.querySelectorAll("nav button").forEach((b) => {
    const on = b.dataset.tab === name;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll("section.tab").forEach((s) => s.classList.toggle("active", s.id === "tab-" + name));
}
document.querySelectorAll("nav button").forEach((button) => {
  button.addEventListener("click", () => showTab(button.dataset.tab));
});
$("events-toggle").addEventListener("click", () => {
  eventsOpen = !eventsOpen;
  $("events-panel").classList.toggle("hidden", !eventsOpen);
});

function _flag(on, reason) { return {enabled: !!on, reason: on ? "" : (reason || "")}; }
function controlFlags() {
  const eng = (state && state.engine) || {};
  const job = (state && state.file) || {};
  const busy = enrollBusy ? "enroll" : ((state && state.busy) || null);
  const engineReady = !!eng.ready;
  const engineLoading = !!eng.loading;
  const fileState = job.state || null;
  const fileControllable = !!job.controllable;
  const fileStopping = !!job.stopping;
  const liveState = liveSnap.state || "idle";
  const diarSwitchable = eng.diarization_switchable !== false;
  const derSwitchable = eng.der_profile_switchable !== false;
  const vpSwitchable = eng.voiceprint_switchable !== false;
  const hasFileResult = !!(fileResult || (job.result && !fileCleared));
  const hasSelectedFile = !!selectedFile;
  const micAvailable = !system || !!(system.audio && system.audio.available);
  const voiceprintOn = !!eng.voiceprint;
  const hostBusy = (state && state.busy) || null;
  const locked = hostBusy === "file" || hostBusy === "live" || enrollBusy;
  const switching = locked || engineLoading;
  const fileRunning = hostBusy === "file" && fileState === "running" && fileControllable && !fileStopping && !enrollBusy;
  const liveRunning = liveState === "running" && !enrollBusy;
  const canStart = engineReady && !locked && !engineLoading;
  const switchReason = enrollBusy ? "事前登録が終わるまで待てません。"
    : locked ? "処理中は切り替えられません。"
    : engineLoading ? "エンジンを読み込み中です。"
    : "このビルドでは切り替えられません。";
  return {
    file_start: _flag(canStart && hasSelectedFile,
      !hasSelectedFile ? "ファイルを選んでください。"
      : !engineReady ? "エンジンの準備完了を待っています。" : "別の処理が終わるまで開始できません。"),
    file_pause: _flag(fileRunning, "処理中だけ一時停止できます。"),
    file_stop: _flag(fileRunning, "処理中だけ停止できます。"),
    file_cancel: _flag(fileRunning, "処理中だけ取り消せます。"),
    file_clear: _flag(hostBusy !== "file" && !enrollBusy, "処理中は結果を消せません。"),
    file_relabel: _flag(hasFileResult && !switching && !(fileResult && fileResult.reopened),
      !hasFileResult ? "結果が出てから、人数を指定して振り直せます。"
        : (fileResult && fileResult.reopened) ? "開き直した文字起こしでは振り直せません（声の特徴は保存していません）。" : "処理中は振り直せません。"),
    live_start: _flag(engineReady && micAvailable && !enrollBusy && (hostBusy === null || hostBusy === "mictest"),
      !micAvailable ? "マイクを使えません。"
      : !engineReady ? "エンジンの準備完了を待っています。" : "別の処理が終わるまで開始できません。"),
    live_pause: _flag(liveRunning, "録音中だけ一時停止できます。"),
    live_stop: _flag(liveRunning, "録音中だけ停止できます。"),
    live_clear: _flag(hostBusy !== "live" && !enrollBusy, "処理中は結果を消せません。"),
    mictest: _flag(micAvailable && hostBusy !== "file" && hostBusy !== "live" && !enrollBusy,
      !micAvailable ? "マイクを使えません。" : "文字起こし中はマイクテストできません。"),
    engine_reload: _flag(!switching, switchReason),
    engine_diar: _flag(diarSwitchable && !switching, switchReason),
    engine_der: _flag(derSwitchable && !switching, switchReason),
    engine_vp: _flag(vpSwitchable && !switching, switchReason),
    dict_apply: _flag(!switching, "処理中は辞書を適用できません。"),
    dict_clear: _flag(!switching, "処理中は辞書を解除できません。"),
    enroll_file: _flag(engineReady && voiceprintOn && !switching,
      !voiceprintOn ? "声紋識別を ON にしてください。"
      : !engineReady ? "エンジンの準備完了を待っています。" : "処理中は事前登録できません。"),
    enroll_mic: _flag(engineReady && voiceprintOn && !switching,
      !voiceprintOn ? "声紋識別を ON にしてください。"
      : !engineReady ? "エンジンの準備完了を待っています。" : "処理中は事前登録できません。"),
    enroll_cancel: _flag(enrollBusy, "マイク登録中だけ中止できます。"),
    quit: _flag(true)
  };
}
Object.values(CONTROL_IDS).forEach((id) => {
  const node = $(id);
  if (node && node.title) node.dataset.tip = node.title;
});
function applyControls() {
  const flags = controlFlags();
  for (const [key, id] of Object.entries(CONTROL_IDS)) {
    const node = $(id);
    if (!node) continue;
    const flag = flags[key];
    node.disabled = !flag.enabled;
    node.title = flag.enabled ? (node.dataset.tip || "") : (flag.reason || "");
  }
  const job = state && state.file;
  const filePaused = !!(job && job.state === "running" && job.paused && !job.stopping);
  $("file-pause").dataset.paused = filePaused ? "1" : "0";
  $("file-pause").textContent = filePaused ? "再開" : "一時停止";
  $("live-pause").dataset.paused = liveSnap.paused ? "1" : "0";
  $("live-pause").textContent = liveSnap.paused ? "再開" : "一時停止";
  const hostBusy = state && state.busy;
  $("mictest").textContent = hostBusy === "mictest" ? "マイクテストを止める" : "マイクテスト";
  $("vp-enroll-cancel").classList.toggle("hidden", !enrollBusy);
  $("vp-enroll-progress").classList.toggle("hidden", !enrollBusy);
  const on = !!(state && state.engine && state.engine.voiceprint);
  document.querySelectorAll(".pick-bar").forEach((bar) => bar.classList.toggle("hidden", !on));
  const eng = state && state.engine;
  if (eng) {
    const diar = $("engine-diar");
    if (document.activeElement !== diar) diar.checked = !!eng.diarization;
    const der = $("engine-der");
    if (document.activeElement !== der) der.checked = !!eng.der_profile;
    const vp = $("engine-vp");
    if (document.activeElement !== vp) vp.checked = !!eng.voiceprint;
    patchTextproc(eng, hostBusy);
  }
  patchVoiceprint();
  patchPickBars();
}

function rows(table, entries) {
  table.replaceChildren(...entries.map(([key, value]) => {
    const cell = el("td");
    if (value instanceof Node) cell.append(value); else cell.textContent = value === null || value === undefined || value === "" ? "–" : String(value);
    return el("tr", {}, el("th", {}, key), cell);
  }));
}
function errorOf(part) { return part && part.error ? "取得できません: " + part.error : null; }
function renderSystem(info) {
  system = info;
  renderRequirements(info.requirements);
  const out = [];
  const os = info.os || {}, py = info.python || {}, cpu = info.cpu || {}, mem = info.memory || {};
  out.push(["OS", errorOf(os) || `${os.platform || ""}`]);
  out.push(["コンピューター名", os.hostname]);
  out.push(["CPU", errorOf(cpu) || cpu.name]);
  out.push(["コア数", errorOf(cpu) || `物理 ${cpu.physical_cores ?? "–"} / 論理 ${cpu.logical_cores ?? "–"}`]);
  out.push(["メモリ", errorOf(mem) || `${fmtBytes(mem.total_bytes)}（空き ${fmtBytes(mem.available_bytes)}）`]);
  const power = info.power;
  if (power && !power.error) {
    out.push(["電源", (power.ac_power === false ? "バッテリー" : power.ac_power ? "AC 電源" : "不明")
      + (power.battery_percent !== null && power.battery_percent !== undefined ? `（残量 ${power.battery_percent}%）` : "")
      + (power.battery_saver ? "・省電力モード" : "")]);
  }
  const product = info.product || {};
  out.push(["製品", `${product.name || "sherpa-embed-asr"}（${product.asr || "zipformer-ja"}、ASR ${product.asr_default_device || "CPU"} 既定）`]);
  out.push(["話者分離", "ブラウザ版は既定 ON（画面の「話者分離」で切替。ライブラリ自体の既定は OFF）"]);
  out.push(["声紋識別", "ブラウザ版は既定 ON（登録した名前は会議をまたぐ）"]);
  out.push(["会議向け閾値", "環境タブの「会議向け閾値」で ON（change 0.40 / absorb 0.08。--der-profile でも可）"]);
  const adapters = info.display_adapters;
  if (Array.isArray(adapters)) {
    adapters.forEach((a, i) => out.push([`ディスプレイ ${i + 1}`, `${a.name}（ドライバ ${a.driver_version || "–"}、${a.driver_date || "–"}）`]));
  } else if (adapters && adapters.error) out.push(["ディスプレイ", errorOf(adapters)]);
  const ov = info.openvino || {};
  if (ov.error) {
    out.push(["OpenVINO", errorOf(ov)]);
  } else if (!ov.installed) {
    out.push(["OpenVINO", ov.reason || "なし（CPU 既定）"]);
  } else {
    const devices = ov.devices || [];
    if (!devices.length) {
      out.push(["OpenVINO", `あり${ov.version ? " " + ov.version : ""}（デバイスなし）`]);
    } else {
      devices.forEach((d) => {
        const extra = [];
        if (d.gpu_device_total_mem_size) extra.push("メモリ " + fmtBytes(d.gpu_device_total_mem_size));
        if (d.gpu_execution_units_count) extra.push("EU " + d.gpu_execution_units_count);
        out.push([`OpenVINO ${d.device}`, `${d.full_device_name || "あり"}${extra.length ? "（" + extra.join("、") + "）" : ""}`]);
      });
    }
    if (!product.openvino_ep_opt_in) {
      out.push(["OpenVINO EP", "未有効（CPU 既定。有効化は SHERPA_ONNX_OPENVINO=1）"]);
    } else {
      out.push(["OpenVINO EP", "opt-in 有効（SHERPA_ONNX_OPENVINO=1）"]);
    }
  }
  const ort = info.onnxruntime || {};
  out.push(["ONNX Runtime", errorOf(ort) || (ort.installed ? (ort.providers || []).join(", ") : "（sherpa 同梱 ORT を使用）")]);
  out.push(["Python", errorOf(py) || `${py.version}${py.embedded ? "（同梱）" : ""}`]);
  const pk = info.packages || {};
  if (!pk.error) out.push(["パッケージ", Object.entries(pk).map(([k, v]) => `${k} ${v || "なし"}`).join("、")]);
  const bundle = info.bundle || {};
  if (!bundle.error) {
    const paths = bundle.paths || {};
    out.push(["配布フォルダ", paths.install_root]);
    out.push(["Zipformer モデル", paths.zipformer_model_dir || paths.openvino_model_dir || "–"]);
    if (paths.vad_model) out.push(["VAD モデル", paths.vad_model]);
    const caches = bundle.compile_caches || [];
    if (caches.length) out.push(["コンパイルキャッシュ", caches.map((c) => `${c.path}（${c.files} 件）`).join("、")]);
    out.push(["ディスクの空き", fmtBytes(bundle.disk_free_bytes)]);
  }
  fillAsrDevices(product);
  const audio = info.audio || {};
  out.push(["マイク", errorOf(audio) || (audio.available ? (audio.devices || []).map((d) => `${d.is_default ? "★" : ""}${d.name}${d.host_api ? ` [${d.host_api}]` : ""}`).join("、") : audio.reason)]);
  rows($("system-table"), out);
  const missing = $("bundle-missing");
  missing.replaceChildren();
  if (bundle.error) missing.append(el("div", {class: "notice bad"}, errorOf(bundle)));
  else if ((bundle.missing || []).length) {
    missing.append(el("div", {class: "notice bad"}, "配布物が足りません: " + bundle.missing.join(" / ")));
  }
  renderMicDevices(audio);
}
const STATUS_LABELS = {ok: "満たす", fail: "不足", warn: "推奨未満", unknown: "不明", skip: "対象外"};
function renderRequirements(req) {
  const box = $("requirements-summary"), table = $("requirements-table");
  if (!req) { box.replaceChildren(); table.replaceChildren(); return; }
  const tone = {ok: "ok", warn: "warn", fail: "bad"}[req.overall] || "warn";
  box.replaceChildren(el("div", {class: "notice " + tone}, req.summary));
  const head = el("tr", {}, ...["判定", "区分", "項目", "必要なスペック", "この PC", "対処"].map((h) => el("th", {}, h)));
  const order = {fail: 0, warn: 1, unknown: 2, ok: 3, skip: 4};
  const checks = [...req.checks].sort((a, b) => (order[a.status] - order[b.status]) || (Number(b.required) - Number(a.required)));
  table.replaceChildren(head, ...checks.map((c) => el("tr", {},
    el("td", {}, el("span", {class: "status " + c.status}, STATUS_LABELS[c.status] || c.status)),
    el("td", {}, c.required ? "必須" : "推奨"),
    el("td", {}, c.label), el("td", {}, c.expected), el("td", {}, c.actual),
    el("td", {class: "advice"}, c.advice || ""))));
}
function renderMicDevices(audio) {
  const select = $("mic-device");
  const current = select.value;
  select.replaceChildren(el("option", {value: ""}, "既定のマイク"));
  (audio.devices || []).forEach((d) => {
    select.append(el("option", {value: String(d.index)}, `${d.index}: ${d.name}${d.host_api ? ` [${d.host_api}]` : ""}${d.is_default ? "（既定）" : ""}`));
  });
  select.value = current;
  const box = $("mic-unavailable");
  const usable = audio.available && !audio.error;
  box.classList.toggle("hidden", usable);
  box.textContent = usable ? "" : "マイクを使えません: " + (audio.reason || audio.error || "不明");
}
async function loadSystem(refresh) {
  try { renderSystem(await api("/api/system" + (refresh ? "?refresh=1" : ""))); }
  catch (error) { $("system-table").replaceChildren(el("tr", {}, el("td", {}, "取得できません: " + error.message))); }
  applyControls();
}
$("system-refresh").addEventListener("click", () => loadSystem(true));

function fillAsrDevices(product) {
  const select = $("engine-device");
  if (!select) return;
  const devices = (product && product.asr_devices) || ["CPU"];
  const current = select.value;
  select.replaceChildren(...devices.map((d) => {
    const label = d === "CPU" ? "CPU（既定）" : d;
    return el("option", {value: d}, label);
  }));
  select.value = devices.includes(current) ? current : (devices.includes("CPU") ? "CPU" : devices[0]);
  select.disabled = devices.length <= 1;
}
function engineKindLabel(kind) {
  return kind === "native" ? "C++" : kind === "python" ? "Python" : "";
}
function engineFlagList(engine) {
  const bits = [];
  const kind = engineKindLabel(engine.engine_kind);
  if (kind) bits.push(kind);
  if (engine.diarization) bits.push("話者分離");
  if (engine.der_profile) bits.push("会議向け閾値");
  if (engine.voiceprint) bits.push("声紋");
  return bits;
}
function renderEngineNow(engine) {
  const table = $("engine-now-table");
  if (!table) return;
  const vp = engine.voiceprint_state || {};
  const profiles = vp.profiles || [];
  let vpText = "OFF";
  if (engine.voiceprint) {
    vpText = (vp.available === false && vp.reason)
      ? `ON（使えていません: ${vp.reason}）`
      : `ON（登録 ${profiles.length} 人）`;
  }
  const kind = engine.engine_kind === "native" ? "C++（native）"
    : engine.engine_kind === "python" ? "Python" : "–";
  const status = engine.error ? ("エラー: " + engine.error)
    : engine.loading ? "読み込み中" : engine.ready ? "準備完了" : "未読み込み";
  rows(table, [
    ["状態", status],
    ["実装", kind],
    ["ASR デバイス", engine.asr_device || engine.requested_device || "–"],
    ["話者分離", engine.diarization ? "ON" : "OFF"],
    ["会議向け閾値", engine.der_profile ? "ON（change 0.40 / absorb 0.08）" : "OFF"],
    ["声紋識別", vpText],
  ]);
}
function renderEngine(engine) {
  const badge = $("engine-badge");
  if (engine.error) { badge.className = "badge bad"; badge.textContent = "エラー: " + engine.error; }
  else if (engine.loading) { badge.className = "badge warn"; badge.textContent = `読み込み中… ${fmtSec(engine.load_elapsed)}`; }
  else if (engine.ready) {
    const ovOptIn = !!(system && system.product && system.product.openvino_ep_opt_in);
    const fallback = ((state && state.events) || []).some((e) => e.code === "asr_device_fallback" || e.code === "ov_fallback");
    const fell = ovOptIn && engine.asr_device === "CPU" && (fallback || engine.requested_device === "GPU");
    const flags = engineFlagList(engine);
    const flagText = flags.length ? "・" + flags.join("・") : "";
    badge.className = "badge " + (fell ? "warn" : "ok");
    // short in the header (one line); the details on hover and in the 環境 tab
    badge.title = `準備完了（ASR: ${engine.asr_device || "CPU"}${fell ? "・OpenVINO から CPU へフォールバック" : ""}${flagText}、読み込み ${fmtSec(engine.load_seconds)}）`;
    badge.textContent = fell ? "準備完了（CPU へフォールバック）" : "準備完了";
  } else { badge.className = "badge"; badge.textContent = "準備中…"; }
  if (engine.error || engine.loading) badge.title = badge.textContent;
  const select = $("engine-device");
  if (document.activeElement !== select) {
    const want = engine.requested_device || "CPU";
    if ([...select.options].some((o) => o.value === want)) select.value = want;
  }
  renderEngineNow(engine);
}
$("engine-diar").addEventListener("change", async () => {
  const on = $("engine-diar").checked;
  $("engine-diar").disabled = true;
  try { await post("/api/diarization", {on}); } catch (error) { showError(error); $("engine-diar").checked = !on; }
  refresh();
});
$("engine-der").addEventListener("change", async () => {
  const on = $("engine-der").checked;
  $("engine-der").disabled = true;
  try { await post("/api/der-profile", {on}); } catch (error) { showError(error); $("engine-der").checked = !on; }
  refresh();
});
$("engine-vp").addEventListener("change", async () => {
  const on = $("engine-vp").checked;
  $("engine-vp").disabled = true;
  try { await post("/api/voiceprint", {on}); } catch (error) { showError(error); $("engine-vp").checked = !on; }
  refresh();
});
$("engine-reload").addEventListener("click", async () => {
  try { await post("/api/engine", {device: $("engine-device").value}); refresh(); } catch (error) { showError(error); }
});
// The window / tab closes (✗, Alt+F4, closing the browser): tell the server.
// It ends the app the same way as 「終了」 unless a page comes back within
// a few seconds (a reload does). keepalive: the request outlives the page.
window.addEventListener("pagehide", (event) => {
  if (event.persisted || closed) return; // kept in the back/forward cache, or 「終了」 already
  try {
    fetch("/api/bye", {method: "POST", keepalive: true,
      headers: {...HEADERS, "Content-Type": "application/json"}, body: "{}"});
  } catch (e) { /* the server ends by itself later (no page asking) */ }
});
function stopPolling() {
  closed = true;
  if (refreshTimer) { clearTimeout(refreshTimer); refreshTimer = null; }
  clearTimeout(liveTimer);
  if (liveAbort) { try { liveAbort.abort(); } catch (e) { /* 無視 */ } }
  if (refreshAbort) { try { refreshAbort.abort(); } catch (e) { /* 無視 */ } }
}
function showQuitDialog() {
  $("quit-dialog").classList.remove("hidden");
  $("quit-yes").focus();
}
function hideQuitDialog() {
  const box = $("quit-dialog");
  if (box) box.classList.add("hidden");
}
async function requestQuit() {
  stopPolling();
  document.body.replaceChildren(el("main", {}, el("div", {class: "panel"}, "終了しています…")));
  // keepalive: ポーリング切断や画面差し替えで POST が消えない。
  // abort しない: 打ち切るとサーバが終了要求を受け取らない。
  try {
    await Promise.race([
      fetch("/api/shutdown", {
        method: "POST",
        headers: {...HEADERS, "Content-Type": "application/json"},
        body: "{}",
        keepalive: true,
      }),
      new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), 4000)),
    ]);
  } catch (e) { /* サーバが先に止まった / 応答待ち */ }
  document.body.replaceChildren(el("main", {}, el("div", {class: "panel"}, "終了しました。このタブは閉じてかまいません。")));
}
$("quit").addEventListener("click", showQuitDialog);
$("quit-no").addEventListener("click", hideQuitDialog);
$("quit-yes").addEventListener("click", requestQuit);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") hideQuitDialog();
});

function renderDictionary(info) {
  const box = $("dict-status");
  if (info.unsupported) { box.textContent = "このエンジンは用語辞書に対応していません。"; return; }
  if (info.error) { box.className = "notice bad"; box.textContent = "辞書を読めません: " + info.error; return; }
  box.className = "muted";
  if (!info.enabled) {
    box.textContent = info.pending_path ? `次の読み込みで使う辞書: ${info.pending_path}` : "辞書なし（configs/terms.json を置くか、ここで指定してください）";
    return;
  }
  const name = String(info.path).split(/[\\/]/).pop();
  box.textContent = `使用中: ${name}（用語 ${info.terms}・別名 ${info.aliases}・読み ${info.reading_keys ?? 0}・あいまい補正キー ${info.fuzzy_keys}・ホットワード ${info.hotwords}${info.hotwords_score != null ? "、強さ " + info.hotwords_score : ""}）`;
}
let dictEdited = false;
function fillDictionaryEditor(info) {
  if (dictEdited || info.content == null) return;
  $("dict-text").value = info.content;
  const fmt = {json: "json", csv: "csv", tsv: "tsv"}[info.format] || "auto";
  $("dict-format").value = fmt;
}
$("dict-text").addEventListener("input", () => { dictEdited = true; });
$("dict-file").addEventListener("change", async () => {
  const file = $("dict-file").files[0];
  if (!file) return;
  $("dict-text").value = (await file.text()).replace(/^\ufeff/, "");
  const ext = file.name.split(".").pop().toLowerCase();
  $("dict-format").value = {json: "json", csv: "csv", tsv: "tsv"}[ext] || "auto";
  dictEdited = true;
});
async function loadDictionary() {
  try { const info = await api("/api/dictionary"); renderDictionary(info); fillDictionaryEditor(info); } catch (error) { $("dict-status").textContent = "取得できません: " + error.message; }
}
$("dict-apply").addEventListener("click", async () => {
  const content = $("dict-text").value;
  if (!content.trim()) { showError(new Error("辞書が空です。用語を 1 行に 1 語書くか、ファイルを読み込んでください。")); return; }
  try {
    const r = await post("/api/dictionary", {content, format: $("dict-format").value, hotwords_score: $("dict-score").value});
    dictEdited = false;
    $("dict-status").className = "muted";
    $("dict-status").textContent = `${r.entries} 語を登録しました。エンジンを読み直しています…`;
    refresh();
  } catch (error) { showError(error); }
});
$("dict-clear").addEventListener("click", async () => {
  try { await post("/api/dictionary", {clear: true}); $("dict-text").value = ""; dictEdited = false; refresh(); } catch (error) { showError(error); }
});

function renderEvents(events) {
  const box = $("events");
  $("events-count").textContent = String((events || []).length);
  if (!events.length) { box.textContent = "まだありません。"; return; }
  box.replaceChildren(...events.slice().reverse().map((e) =>
    el("div", {}, el("span", {class: "muted"}, e.at.slice(11, 19) + " "), `[${e.source}] ${e.message}`)));
}
function verdictBadge(run) {
  if (run.error) return el("span", {class: "badge bad"}, "失敗");
  if (run.kind === "file") return el("span", {class: "badge " + (run.rtf <= 1 ? "ok" : "warn")}, run.rtf <= 1 ? "実時間より速い" : "実時間より遅い");
  if (run.verdict) return el("span", {class: "badge " + (run.verdict.ok ? "ok" : "warn")}, run.verdict.ok ? "追いついた" : "追いつかない");
  return "";
}
function renderRuns(runs) {
  const head = el("tr", {}, ...["種類", "開始", "ASR", "音声", "RTF", "判定"].map((h) => el("th", {class: h === "音声" || h === "RTF" ? "num" : ""}, h)));
  const body = runs.map((r) => el("tr", {},
    el("td", {}, r.kind === "file" ? "ファイル: " + r.name : "リアルタイム"),
    el("td", {}, (r.started_at || "").replace("T", " ").slice(0, 19)),
    el("td", {}, r.asr_device || (r.asr_devices || []).join("→") || "–"),
    el("td", {class: "num"}, fmtSec(r.audio_seconds ?? r.heard_seconds)),
    el("td", {class: "num"}, (r.rtf ?? r.compute_rtf ?? "–").toString()),
    el("td", {}, verdictBadge(r), r.error ? " " + r.error : "")));
  $("runs-table").replaceChildren(head, ...(body.length ? body : [el("tr", {}, el("td", {class: "muted", colspan: "6"}, "まだありません。"))]));
}
// The file transcript as the server sent it: rows kept here, the server sends
// only the rows changed since our versions (a long meeting was re-sent in
// full four times a second). applyTranscript rebuilds state.file's lists.
const fileRows = {job: "", segments: {ver: 0, rows: []}, turns: {ver: 0, rows: []}};
function applyRows(mine, patch) {
  if (!patch) return;
  mine.rows.length = patch.len;
  for (const [i, row] of patch.rows) mine.rows[i] = row;
  mine.ver = patch.ver;
}
function applyTranscript(file) {
  const t = file && file.transcript;
  if (!t) return;
  if (t.job !== fileRows.job) {
    fileRows.job = t.job;
    fileRows.segments = {ver: 0, rows: []};
    fileRows.turns = {ver: 0, rows: []};
  }
  applyRows(fileRows.segments, t.segments);
  applyRows(fileRows.turns, t.turns);
  // the lists the rest of the page reads (same objects while unchanged: rows are reused)
  file.segments = fileRows.segments.rows.slice();
  file.turns = fileRows.turns.rows.slice();
  if (file.result) {
    file.result.segments = file.segments;
    file.result.turns = file.turns;
    file.result.text = file.segments.map((s) => s.text || "").join("");
  }
}
async function refresh() {
  if (closed) return;
  refreshAbort = new AbortController();
  try {
    const q = new URLSearchParams({fjob: fileRows.job, fseg: String(fileRows.segments.ver), fturn: String(fileRows.turns.ver)});
    state = await api("/api/state?" + q.toString(), {signal: refreshAbort.signal});
    applyTranscript(state.file);
    if (closed) return;
    $("fatal").classList.add("hidden");
  } catch (error) {
    if (closed) return;
    $("fatal").textContent = "アプリに接続できません（終了したかもしれません）: " + error.message;
    $("fatal").classList.remove("hidden");
    return;
  }
  renderEngine(state.engine);
  renderEvents(state.events);
  renderRuns(state.runs);
  showTurnOptions(state.turn_options, state.turn_defaults);
  renderFile(state);
  applyControls();
  renderLoadTable(state.loads || []);
  if (state.engine && state.engine.ready !== lastDictReady) { lastDictReady = state.engine.ready; loadDictionary(); }
}
function renderLoadTable(loads) {
  const table = $("loads-table");
  if (!loads.length) { table.replaceChildren(el("tr", {}, el("td", {class: "muted"}, "まだありません。"))); return; }
  const head = el("tr", {}, ...["時刻", "指定", "ASR", "秒", "内訳", "エラー"].map((h) => el("th", {class: h === "秒" ? "num" : ""}, h)));
  table.replaceChildren(head, ...loads.map((l) => el("tr", {},
    el("td", {}, l.at.replace("T", " ").slice(0, 19)), el("td", {}, l.requested_device), el("td", {}, l.asr_device || "–"),
    el("td", {class: "num"}, l.seconds ?? "–"),
    el("td", {}, Object.entries(l.breakdown || {}).map(([k, v]) => `${k} ${v}s`).join("、") || "–"),
    el("td", {}, l.error || ""))));
}

function pickFile(file) {
  selectedFile = file || null;
  $("file-status").textContent = selectedFile ? `${selectedFile.name}（${(selectedFile.size / 1024 / 1024).toFixed(1)} MB）` : "右の設定からファイルを選ぶと、進行状況がここに出ます。";
  applyControls();
}
$("file-input").addEventListener("change", (e) => pickFile(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => pickFile(e.dataTransfer.files[0]));
$("file-start").addEventListener("click", async () => {
  if (!selectedFile) return;
  if (selectedFile.size > MAX_UPLOAD) { showError(new Error("ファイルが大きすぎます（上限 1024 MB）。")); return; }
  $("file-start").disabled = true;
  $("file-status").textContent = "送信中…";
  try {
    await api("/api/transcribe", {method: "POST", body: selectedFile,
      headers: {...HEADERS, "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(selectedFile.name)}});
  } catch (error) { showError(error); }
  refresh();
});
$("file-pause").addEventListener("click", async () => {
  const paused = $("file-pause").dataset.paused === "1";
  try { await post(paused ? "/api/file/resume" : "/api/file/pause"); } catch (error) { showError(error); }
  refresh();
});
$("file-stop").addEventListener("click", async () => {
  try { await post("/api/file/stop"); } catch (error) { showError(error); }
  refresh();
});
$("file-cancel").addEventListener("click", async () => {
  if (!confirm("このファイルの文字起こしを取り消しますか？（結果は残りません）")) return;
  try { await post("/api/file/cancel"); } catch (error) { showError(error); }
  refresh();
});
$("file-clear").addEventListener("click", () => {
  if (state && state.busy === "file") {
    showError(new Error("処理中は結果を消せません。"));
    return;
  }
  const job = state && state.file;
  const r = job && job.result;
  if (r) $("file-result").dataset.shown = r.started_at + r.name;
  fileCleared = true;
  fileResult = null;
  selectedSeg = null;
  $("file-transcript").replaceChildren(el("span", {class: "muted"}, "結果を消しました。"));
  $("file-cards").replaceChildren();
  $("file-warnings").replaceChildren();
  $("file-stages").replaceChildren();
  $("file-status").textContent = "結果を消しました。";
  applyControls();
});
$("file-relabel").addEventListener("click", async () => {
  const n = Math.max(0, Math.min(64, parseInt($("file-num-speakers").value || "0", 10) || 0));
  $("file-relabel").disabled = true;
  $("file-relabel-status").textContent = "振り直しています…";
  try {
    const r = await post("/api/file/relabel", {num_speakers: n});
    fileResult = r;
    $("file-result").dataset.shown = r.started_at + r.name;
    showSpeakers(r);
    fillTranscript($("file-transcript"), r.segments, r.turns || [], views.file, null);
    $("file-relabel-status").textContent = n ? `${n} 人指定で振り直しました（${r.speakers} 人）` : `自動で振り直しました（${r.speakers} 人）`;
  } catch (error) { $("file-relabel-status").textContent = ""; showError(error); }
  applyControls();
});
function showSpeakers(r) {
  $("file-speakers").textContent = r && r.speakers != null ? `${r.speakers} 人` + (r.num_speakers ? `（${r.num_speakers} 人指定）` : "（自動）") : "-";
}
function speechSpan(s) {
  const t0 = s.speech_t0 != null ? s.speech_t0 : ((s.parts && s.parts[0] && s.parts[0].speech_t0 != null) ? s.parts[0].speech_t0 : s.start);
  const last = s.parts && s.parts.length ? s.parts[s.parts.length - 1] : s;
  const t1 = last.speech_t1 != null ? last.speech_t1 : s.end;
  return [t0, t1];
}
function spanKey(t0, t1) {
  return Math.round(Number(t0) * 100) + ":" + Math.round(Number(t1) * 100);
}
function isPending(t0, t1) {
  const key = spanKey(t0, t1);
  return pendingSegs.some((p) => spanKey(p.t0, p.t1) === key);
}
function markPending(t0, t1) {
  if (!isPending(t0, t1)) pendingSegs.push({t0: Number(t0), t1: Number(t1)});
}
function clearPending(t0, t1) {
  const key = spanKey(t0, t1);
  pendingSegs = pendingSegs.filter((p) => spanKey(p.t0, p.t1) !== key);
}
// Another language's model wrote the line (docs/MULTILINGUAL.md): its code, small.
function langBadge(s) {
  const lang = s.language || "";
  return lang ? el("span", {class: "lang", title: `${lang} のモデルで書き起こしました`}, lang.toUpperCase()) : null;
}
function speakerBadge(s) {
  if (s.speaker === "?" && !s.speaker_name) // 話者を聞いて決める: not decided yet
    return el("span", {class: "spk pending", title: "まだ誰か決まっていません（「この声は誰？」に答えると決まります）"}, "？");
  const [t0, t1] = speechSpan(s);
  const held = isPending(t0, t1);
  const status = held ? "pending" : (s.speaker_status || (s.speaker_enrolled ? "identified" : ""));
  const label = held ? (s.speaker_name || s.speaker || "保留")
    : (s.speaker_name || channelLabel(s.speaker) || s.speaker || "話者なし");
  const cls = status === "identified" || s.speaker_enrolled ? "spk identified"
    : status === "pending" ? "spk pending"
    : (status ? "spk unknown" : "spk");
  const title = status ? `${status}${s.speaker_confidence != null ? " " + Number(s.speaker_confidence).toFixed(2) : ""}`
    : (channelLabel(s.speaker) ? `${s.speaker}（話者ごとのマイク）` : "");
  const node = el("span", {class: cls, title}, label);
  // a name the user gave (rename): no voiceprint status next to it
  const userNamed = !s.speaker_enrolled && status !== "identified" && label && !/^spk_\d+$/.test(label) && label !== "話者なし";
  if (userNamed && !held) return node;
  if (held || status === "pending") node.append(" ", el("span", {class: "status warn"}, "保留"));
  else if (status === "identified") node.append(" ", el("span", {class: "status ok"}, "確定"));
  else if (status === "unidentifiable") node.append(" ", el("span", {class: "status warn"}, "保留"));
  else if (status === "unknown") node.append(" ", el("span", {class: "status unknown"}, "不明"));
  return node;
}
function isPicked(t0, t1) {
  return selectedSeg && Math.abs(selectedSeg.t0 - t0) < 0.05 && Math.abs(selectedSeg.t1 - t1) < 0.05;
}
// The text a row shows: 正文 (text, after 正文化 / correction) or 原文 (raw_text).
function shownText(s, textMode) {
  const raw = s.raw_text === undefined || s.raw_text === null ? s.text : s.raw_text;
  return textMode === "raw" ? raw : s.text;
}
// The word a suggestion proposes (what differs from the recognized text), or
// "" when there is none worth adding as a hotword: a 【】 mark only flags a
// doubtful span (no alternative was heard), and a long rewrite is no term.
function suggestedTerm(x, raw) {
  const to = String(x.to || "");
  if (!to || /[【】]/.test(to)) return "";
  if (x.kind !== "correction") return to.length <= 16 ? to : "";
  const a = String(raw || "");
  let i = 0;
  while (i < a.length && i < to.length && a[i] === to[i]) i++;
  let j = 0;
  while (j < a.length - i && j < to.length - i && a[a.length - 1 - j] === to[to.length - 1 - j]) j++;
  const mid = to.slice(i, to.length - j).replace(/^[、。？！\s]+|[、。？！\s]+$/g, "");
  return mid.length >= 2 && mid.length <= 12 ? mid : "";
}
// Same-reading spellings the engine is not sure of (docs/HOMOPHONE.md): the
// text with [原価/喧嘩/other] where a choice is pending. One click picks; the
// engine then decides what that pick settles in the rest of the transcript.
function choiceNode(c) {
  const box = el("span", {class: "homo", title: `読み「${c.reading}」の表記を選べます（選ぶと、同じ読みのほかの箇所も推定し直します）`});
  box.append("[");
  (c.options || []).forEach((o, i) => {
    if (i) box.append("/");
    box.append(el("button", {type: "button", class: "homo-opt" + (o.text === c.current ? " current" : ""),
      "data-homo": String(c.id), "data-text": o.text,
      title: `${Math.round((o.p || 0) * 100)}%` + (o.text === c.current ? "（いまの表記）" : "")}, o.text));
  });
  box.append("/");
  box.append(el("button", {type: "button", class: "homo-opt other", "data-homo": String(c.id), "data-other": "1",
    title: "候補に無い表記を入力します"}, "other"));
  box.append("]");
  return box;
}
// [text nodes and choice widgets] for one final's text; null when the places do not fit the text.
function textWithChoices(text, choices) {
  const list = (choices || []).slice().sort((a, b) => a.at - b.at);
  const out = [];
  let pos = 0;
  for (const c of list) {
    if (c.at < pos || text.substr(c.at, c.len) !== c.current) return null;
    if (c.at > pos) out.push(text.slice(pos, c.at));
    out.push(choiceNode(c));
    pos = c.at + c.len;
  }
  if (pos < text.length) out.push(text.slice(pos));
  return out;
}
// The row's text as nodes: plain, or by finals with their pending choices (正文 only).
function textNodes(s, textMode, text) {
  if (textMode === "raw") return [text];
  const finals = s.parts && s.parts.length ? s.parts : [s];
  if (!finals.some((p) => (p.choices || []).length)) return [text];
  const out = [];
  for (const p of finals) {
    const t = shownText(p, textMode) || "";
    const nodes = textWithChoices(t, p.choices);
    if (nodes === null) return [text]; // stale places: the plain text
    out.push(...nodes);
  }
  return out;
}
// Suggestion lists the user opened, by line (kept across redraws).
const openSuggestions = new Set();
// Suggestions of the 文脈補正 (「提案 N」) are hidden unless asked for: most are
// 【】-marked guesses nobody can act on. The flag is per browser.
let showSuggestions = false;
try { showSuggestions = localStorage.getItem("show-suggestions") === "1"; } catch (e) { /* storage blocked: off */ }
// 【迷った箇所】 of a suggestion as a highlighted span (the brackets mean nothing to a reader).
function doubtNodes(text) {
  const out = [];
  let rest = String(text || "");
  for (;;) {
    const a = rest.indexOf("【"), b = a < 0 ? -1 : rest.indexOf("】", a);
    if (a < 0 || b < 0) break;
    if (a) out.push(rest.slice(0, a));
    out.push(el("mark", {class: "doubt", title: "認識が迷った箇所"}, rest.slice(a + 1, b)));
    rest = rest.slice(b + 1);
  }
  if (rest) out.push(rest);
  return out;
}
// The line's text, then its marks in one piece that never wraps on its own
// (edit, 補正, 提案 N, extras such as （重なり） / N 区間), then — when opened —
// the suggestions as a block under the line. A <details> here broke the line
// after it in Chromium even with display: inline.
function textParts(s, textMode, extras = [], key = "") {
  const text = shownText(s, textMode);
  const raw = s.raw_text === undefined || s.raw_text === null ? s.text : s.raw_text;
  const out = [];
  if (!text && raw && textMode !== "raw") {
    out.push(el("span", {class: "dropped", title: "原文: " + raw}, "（間投詞のみ・正文では省略）"));
  } else {
    const edited = s.edited || (s.parts || []).some((p) => p.edited);
    const tip = [textMode !== "raw" && raw !== text ? "原文: " + raw : "", "ダブルクリックで直せます（直した語は用語に追加）"].filter(Boolean).join("\n");
    out.push(el("span", {class: "txt" + (edited ? " edited" : ""), title: tip}, ...textNodes(s, textMode, text)));
  }
  const tail = el("span", {class: "seg-tail"},
    el("button", {type: "button", class: "edit-btn", title: "この文を直す（直した語は用語に追加）", "aria-label": "この文を直す"}, "✎"));
  if (s.corrected) tail.append(el("span", {class: "tag", title: "文脈補正で直しました"}, "補正"));
  const items = showSuggestions ? (s.suggestions || []) : [];
  let list = null;
  if (items.length) {
    const open = openSuggestions.has(key);
    tail.append(el("button", {type: "button", class: "sugg-toggle", "aria-expanded": open ? "true" : "false",
      title: "決めきれなかったため自動では直していない候補（クリックで開閉）"}, `提案 ${items.length} ${open ? "▴" : "▾"}`));
    list = el("div", {class: "sugg-list" + (open ? " open" : "")});
    const offered = new Set();
    for (const x of items) {
      const line = el("span", {class: "sugg-item"}, ...(x.kind === "correction"
        ? ["聞き直した候補「", ...doubtNodes(x.to), "」", x.prob ? `（${Math.round(x.prob * 100)}%）` : ""]
        : [`表記「${x.from}→${x.to}」`]));
      const term = suggestedTerm(x, raw);
      if (term && !offered.has(term)) {
        offered.add(term);
        line.append(el("button", {type: "button", class: "hw-take", "data-hw": term,
          title: `「${term}」を用語に追加して、次の確定から認識しやすくします`}, `＋「${term}」を用語に`));
      }
      list.append(line);
    }
  }
  for (const x of extras) if (x) tail.append(x);
  out.push(tail);
  if (list) out.push(list);
  return out;
}
// Which speaker each line showed at the last render, per transcript box: a line
// whose speaker changed since flashes, so automatic relabels are noticed but
// do not move anything (docs/REALTIME_FEEDBACK.md).
const shownSpeakers = {};
function speakerMark(boxId, t0, t1, s) {
  const seen = shownSpeakers[boxId] || (shownSpeakers[boxId] = new Map());
  const key = spanKey(t0, t1);
  const now = s.speaker || "";
  const before = seen.get(key);
  seen.set(key, now);
  if (before === undefined || before === now) return "";
  return s.speaker_by === "user" ? "user" : "auto";
}
// ▶ on each final: plays that span of the audio (the file, or the live
// session's microphone) from the server; ■ while playing stops it.
let player = null;
function playButton(t0, t1, speaker) {
  const ch = /^ch_(\d+)$/.exec(speaker || "");
  const playing = player && player.t0 === t0 && player.t1 === t1;
  return el("button", {type: "button", class: "play-btn" + (playing ? " playing" : ""),
    title: "この区間の音声を再生", "aria-label": playing ? "再生を止める" : "この区間の音声を再生",
    "data-t0": String(t0), "data-t1": String(t1), "data-ch": ch ? ch[1] : ""}, playing ? "■" : "▶");
}
function stopPlayer() {
  if (!player) return;
  player.audio.pause();
  URL.revokeObjectURL(player.url);
  document.querySelectorAll(".play-btn.playing").forEach((b) => {
    b.classList.remove("playing"); b.textContent = "▶"; b.setAttribute("aria-label", "この区間の音声を再生");
  });
  player = null;
}
async function playClip(box, btn) {
  const t0 = Number(btn.dataset.t0), t1 = Number(btn.dataset.t1);
  const same = player && player.t0 === t0 && player.t1 === t1;
  stopPlayer();
  if (same) return;
  const src = box.id === "live-transcript" ? "live" : "file";
  const q = new URLSearchParams({src, t0: String(t0), t1: String(t1)});
  if (btn.dataset.ch) q.set("ch", btn.dataset.ch);
  const mine = {t0, t1, audio: new Audio(), url: ""};
  player = mine;
  btn.classList.add("playing"); btn.textContent = "■"; btn.setAttribute("aria-label", "再生を止める");
  try {
    const response = await fetch("/api/audio?" + q.toString(), {headers: HEADERS});
    if (!response.ok) {
      let msg = response.statusText;
      try { msg = (await response.json()).error || msg; } catch (e) { /* not JSON */ }
      throw new Error(msg);
    }
    const blob = await response.blob();
    if (player !== mine) return; // another ▶ meanwhile
    mine.url = URL.createObjectURL(blob);
    mine.audio.src = mine.url;
    mine.audio.addEventListener("ended", () => { if (player === mine) stopPlayer(); });
    await mine.audio.play();
  } catch (error) {
    if (player === mine) stopPlayer();
    showError(error);
  }
}
// Everything a row's element depends on: its data and the screen state
// around it (selection, held speaker, open suggestions, playing).
function rowKey(item, open, textMode) {
  const [t0, t1] = speechSpan(item);
  const playing = player && player.t0 === item.start && player.t1 === item.end;
  return [JSON.stringify(item), textMode, open ? 1 : 0, isPicked(t0, t1) ? 1 : 0, isPending(t0, t1) ? 1 : 0,
    openSuggestions.has(spanKey(t0, t1)) ? 1 : 0, playing ? 1 : 0, showSuggestions ? 1 : 0].join("\u0001");
}
// The library's two steps on each line (docs/POSTPROCESS.md §7): the ASR's
// text is shown as soon as it comes (stage "asr", tagged ASR), then the text
// post-processing (正文化) replaces it. The tooltip gives how long each took.
function stageOf(x) {
  if (x.stage === "asr") return "asr";
  return (x.parts || []).some((p) => p.stage === "asr") ? "asr" : "";
}
function lagTitle(x) {
  const parts = (x.parts && x.parts.length ? x.parts : [x]);
  const last = parts[parts.length - 1] || {};
  const bits = [];
  if (last.asr_lag != null) bits.push(`話し終わりから文字まで ${Number(last.asr_lag).toFixed(2)} 秒`);
  if (last.text_lag != null) bits.push(`正文化 +${Number(last.text_lag).toFixed(2)} 秒`);
  else if (stageOf(x) === "asr") bits.push("正文化を待っています");
  return bits.join("・");
}
function stageTag(x) {
  return stageOf(x) === "asr" ? el("span", {class: "stage-tag", title: "ASR の文字（正文化の前）"}, "ASR") : null;
}
function latencyCards(lat) {
  if (!lat || !lat.asr) return [];
  const out = [card("文字まで（話し終わりから）", `${fmtSec(lat.asr.median)}（p90 ${fmtSec(lat.asr.p90)}）`)];
  if (lat.text) out.push(card("正文化まで（文字から）", `+${fmtSec(lat.text.median)}（p90 +${fmtSec(lat.text.p90)}）`));
  return out;
}
function segmentLine(s, textMode, boxId) {
  const [t0, t1] = speechSpan(s);
  const changed = speakerMark(boxId || "", t0, t1, s);
  return el("div", {class: "seg" + (isPicked(t0, t1) ? " picked" : "") + (changed ? " spk-changed" : "") + (stageOf(s) ? " stage-asr" : ""), tabindex: "0", role: "button",
    title: changed === "auto" ? "話者を自動で直しました（会議中の振り直し）" : (changed === "user" ? "話者を直しました" : ""),
    "data-t0": String(t0), "data-t1": String(t1), "data-speaker": s.speaker || "", "data-eid": s.engine_speaker || "",
    "data-parts": JSON.stringify([{t0, t1, text: shownText(s, textMode) || ""}])},
    segMeta(playButton(s.start, s.end, s.speaker),
      el("span", {class: "time", title: lagTitle(s)}, `${clock(s.start)} – ${clock(s.end)}`),
      speakerBadge(s), langBadge(s), stageTag(s)),
    segBody(...textParts(s, textMode, [s.overlapped ? el("span", {class: "muted"}, "（重なり）") : null], spanKey(t0, t1))));
}
function turnLine(t, open, textMode, boxId) {
  const parts = (t.parts || []).length;
  const [t0, t1] = speechSpan(t);
  const changed = speakerMark(boxId || "", t0, t1, t);
  return el("div", {class: "seg" + (open ? " open" : "") + (isPicked(t0, t1) ? " picked" : "") + (changed ? " spk-changed" : "") + (stageOf(t) ? " stage-asr" : ""), tabindex: "0", role: "button",
    title: changed === "auto" ? "話者を自動で直しました（会議中の振り直し）" : (changed === "user" ? "話者を直しました" : ""),
    "data-t0": String(t0), "data-t1": String(t1), "data-speaker": t.speaker || "", "data-eid": t.engine_speaker || "",
    "data-parts": JSON.stringify((t.parts && t.parts.length ? t.parts : [t]).map((p) => {
      const [a, b] = speechSpan(p);
      return {t0: a, t1: b, text: shownText(p, textMode) || ""};
    }))},
    segMeta(playButton(t.start, t.end, t.speaker),
      el("span", {class: "time", title: lagTitle(t)}, `${clock(t.start)} – ${clock(t.end)}`),
      speakerBadge(t), langBadge(t), stageTag(t)),
    segBody(...textParts(t, textMode, [t.overlapped ? el("span", {class: "muted"}, "（重なり）") : null,
      parts > 1 ? el("span", {class: "parts"}, `${parts} 区間`) : null], spanKey(t0, t1))));
}
// partials: the text still being heard — one provisional line per utterance
// (the server's board: [{text, t0, t1, channel, speaker, language}], or a
// plain string), at the newest end, inside the same redraw so the scroll
// position is kept. Each is shown as soon as it comes and its final takes
// its place (the final lands where the line was: the lines are in time order).
// Two columns per line: | ▶ time speaker name | text |. The text wraps in its
// own column and never runs under the left one.
function segMeta(...children) { return el("div", {class: "seg-meta"}, ...children); }
function segBody(...children) { return el("div", {class: "seg-body"}, ...children); }
function partialLines(partials) {
  if (!partials) return [];
  if (typeof partials === "string") return partials ? [{text: partials}] : [];
  return partials.filter((p) => p && p.text);
}
function partialRow(p) {
  const who = p.speaker ? (p.speaker_name || p.speaker) : "";
  return el("div", {class: "seg open partial", "aria-live": "off"},
    segMeta(el("span", {class: "time"}, p.t0 != null ? clock(p.t0) + " –" : "…"),
      el("span", {class: "spk"}, who ? who + "・途中" : "途中")),
    segBody(el("span", {class: "ptext"}, (p.language ? `[${String(p.language).toUpperCase()}] ` : "") + p.text)));
}
function fillTranscript(box, segments, turns, mode, openFrom, partial) {
  if (box.dataset.editing === "1") {
    box._pending = [segments, turns, mode, openFrom, partial]; // shown after the edit
    return;
  }
  const target = box.id === "live-transcript" ? "live" : "file";
  const newest = orders[target] === "newest";
  // Only the open "途中" line changed (the reveal ticks 20-25x a second): its
  // text is replaced in place, nothing else is rebuilt. The lines are the
  // same objects between two polls (a poll brings new ones), so comparing
  // their identity is enough — no serializing of the whole transcript per tick.
  const list = mode === "turns" ? turns : segments;
  const plines = partialLines(partial);
  const sig = [mode, openFrom, textModes[target], orders[target], showSuggestions, list.length].join("|");
  const same = box._sig === sig && box._first === list[0] && box._last === list[list.length - 1];
  const pkeys = plines.map((p) => `${p.channel || 0}:${p.t0}`).join(",");
  // (only with provisional lines on screen, and never after a forced rebuild:
  // an editor closing must get its row back)
  if (same && plines.length && box._rowCache && box._pkeys === pkeys && (box._partialEls || []).every((n) => n.isConnected)) {
    // only the provisional texts changed: replace them in place
    plines.forEach((p, i) => { box._partialEls[i].replaceWith(box._partialEls[i] = partialRow(p)); });
    return;
  }
  box._sig = sig;
  box._first = list[0];
  box._last = list[list.length - 1];
  box._pkeys = pkeys;
  box._partialEls = [];
  const atEdge = newest ? box.scrollTop < 40 : box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  // Away from the edge the reader is reading: keep the line at the top of the
  // view where it is (new lines above it must not push it down, a line whose
  // text grew must not shift the ones below).
  let anchor = null;
  if (!atEdge) {
    const top = box.getBoundingClientRect().top;
    for (const row of box.querySelectorAll(".seg[data-t0]")) {
      const r = row.getBoundingClientRect();
      if (r.bottom > top + 1) { anchor = {t0: row.dataset.t0, offset: r.top - top}; break; }
    }
  }
  const textMode = textModes[target];
  // Rows whose content and state did not change keep their element: a poll
  // rebuilt every line (20 ms for 1,000 lines here, several times that on a
  // slow PC, four times a second while a file runs).
  const prevRows = box._rowCache || new Map();
  const nextRows = new Map();
  const lines = list.map((item, i) => {
    const open = mode === "turns" && openFrom !== null && i >= openFrom;
    const key = rowKey(item, open, textMode) + "\u0002" + mode;
    let node = prevRows.get(key);
    if (node) {
      prevRows.delete(key);
      if (node.classList.contains("spk-changed")) { node.classList.remove("spk-changed"); node.removeAttribute("title"); }
    } else {
      node = mode === "turns" ? turnLine(item, open, textMode, box.id + ":turns") : segmentLine(item, textMode, box.id + ":segs");
    }
    nextRows.set(key, node);
    return node;
  });
  box._rowCache = nextRows;
  for (const p of plines) {
    const row = partialRow(p);
    box._partialEls.push(row);
    lines.push(row);
  }
  if (newest) lines.reverse(); // the latest line on top: no scrolling to follow a meeting
  box.replaceChildren(...(lines.length ? lines : [el("span", {class: "muted"}, "文字は出ませんでした。")]));
  if (atEdge) { box.scrollTop = newest ? 0 : box.scrollHeight; return; }
  if (!anchor) return;
  // the same line (a turn that grew keeps its start), else the nearest earlier one
  let row = null;
  const want = Number(anchor.t0);
  for (const r of box.querySelectorAll(".seg[data-t0]")) {
    const t = Number(r.dataset.t0);
    if (Math.abs(t - want) < 0.005) { row = r; break; }
    if (t <= want && (!row || t > Number(row.dataset.t0))) row = r;
  }
  if (row) box.scrollTop += row.getBoundingClientRect().top - box.getBoundingClientRect().top - anchor.offset;
}
// Transcript order per tab (newest first by default; remembered in this browser).
const orders = {file: "newest", live: "newest"};
try {
  for (const k of Object.keys(orders)) {
    const v = localStorage.getItem("order:" + k);
    if (v === "newest" || v === "oldest") orders[k] = v;
  }
} catch (e) { /* storage blocked: defaults */ }
document.querySelectorAll(".order").forEach((group) => {
  const target = group.dataset.target;
  group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.order === orders[target]));
  group.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    orders[target] = button.dataset.order;
    try { localStorage.setItem("order:" + target, orders[target]); } catch (e) { /* ignore */ }
    group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === button));
    if (target === "file" && fileResult) {
      fillTranscript($("file-transcript"), fileResult.segments, fileResult.turns || [], views.file, null);
    }
    if (target === "live" && (liveSegs.length || liveTurns.length)) renderLiveTranscript(null);
    const box = $(target === "live" ? "live-transcript" : "file-transcript");
    box.scrollTop = orders[target] === "newest" ? 0 : box.scrollHeight;
  });
});
// Right pane: status on top, then one of 設定 / 表示 / 話者 at a time, so the
// pane fits the window and only the transcript scrolls.
const sideTabs = {file: "settings", live: "settings"};
function showSide(target, name) {
  sideTabs[target] = name;
  const tab = $("tab-" + target);
  tab.querySelectorAll(".side-tabs button").forEach((b) => {
    const on = b.dataset.side === name;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  // its own class: "hidden" on these panels belongs to other rules (speaker tools off without diarization)
  tab.querySelectorAll("[data-side-panel]").forEach((p) => p.classList.toggle("side-off", p.dataset.sidePanel !== name));
}
document.querySelectorAll(".side-tabs").forEach((group) => {
  group.addEventListener("click", (event) => {
    const b = event.target.closest("button");
    if (b) showSide(group.dataset.target, b.dataset.side);
  });
  showSide(group.dataset.target, sideTabs[group.dataset.target]);
});
function bindTranscriptClicks(id) {
  const box = $(id);
  if (!box || box.dataset.vpBound) return;
  box.dataset.vpBound = "1";
  const pick = (row) => {
    if (!row || row.dataset.t0 == null) return;
    selectedSeg = {t0: Number(row.dataset.t0), t1: Number(row.dataset.t1), speaker: row.dataset.speaker || "",
      eid: row.dataset.eid || "", target: id === "live-transcript" ? "live" : "file"};
    box.querySelectorAll(".seg").forEach((s) => s.classList.toggle("picked", s === row));
    const other = id === "file-transcript" ? $("live-transcript") : $("file-transcript");
    if (other) other.querySelectorAll(".seg.picked").forEach((s) => s.classList.remove("picked"));
    patchPickBars();
    patchVoiceprint();
    refreshSpeakers();
    showSide(id === "live-transcript" ? "live" : "file", "speaker"); // the line was clicked to fix its speaker
  };
  box.addEventListener("click", (event) => {
    if (event.target.closest(".editor")) return;
    const take = event.target.closest("[data-hw]");
    if (take) { event.stopPropagation(); hotwordAdd([take.dataset.hw]); return; }
    const homo = event.target.closest("[data-homo]");
    if (homo) { event.stopPropagation(); chooseHomophone(homo); return; }
    const toggle = event.target.closest(".sugg-toggle");
    if (toggle) {
      event.stopPropagation();
      const row = toggle.closest(".seg");
      const list = row && row.querySelector(".sugg-list");
      if (!list) return;
      const key = spanKey(Number(row.dataset.t0), Number(row.dataset.t1));
      const open = !list.classList.contains("open");
      list.classList.toggle("open", open);
      if (open) openSuggestions.add(key); else openSuggestions.delete(key);
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      toggle.textContent = toggle.textContent.replace(/[▴▾]$/, open ? "▴" : "▾");
      return;
    }
    const pen = event.target.closest(".edit-btn");
    if (pen) { event.stopPropagation(); startEdit(box, pen.closest(".seg")); return; }
    const play = event.target.closest(".play-btn");
    if (play) { event.stopPropagation(); playClip(box, play); return; }
    pick(event.target.closest(".seg"));
  });
  box.addEventListener("dblclick", (event) => {
    if (event.target.closest(".editor")) return;
    if (event.target.closest(".homo")) return; // a pick, not an edit
    const txt = event.target.closest(".txt");
    if (txt) { event.preventDefault(); startEdit(box, txt.closest(".seg")); }
  });
  box.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (event.target.closest("button")) return; // the line's own buttons (▶, ✎) act by themselves
    // typing in the editor (or the "other" field of a choice): not a line pick
    if (event.target.closest(".editor, textarea, input, select")) return;
    const row = event.target.closest(".seg");
    if (!row) return;
    event.preventDefault();
    pick(row);
  });
}
function vpState() {
  return (state && state.engine && state.engine.voiceprint_state) || {};
}
function speakerName() {
  const fields = [$("vp-name"), ...document.querySelectorAll(".pick-name")];
  for (const field of fields) {
    if (field && field.value.trim()) return field.value.trim();
  }
  return "";
}
function setSpeakerName(value) {
  const v = value || "";
  const active = document.activeElement;
  [$("vp-name"), ...document.querySelectorAll(".pick-name")].forEach((field) => {
    if (field && field !== active) field.value = v;
  });
}
document.querySelectorAll(".pick-name, #vp-name").forEach((field) => {
  field.addEventListener("input", () => setSpeakerName(field.value));
});
function labeledSelection() {
  return !!(selectedSeg && selectedSeg.speaker && !String(selectedSeg.speaker).startsWith("spk_") && !isPending(selectedSeg.t0, selectedSeg.t1));
}
function patchPickBars() {
  const selected = selectedSeg
    ? `選択 ${clock(selectedSeg.t0)}–${clock(selectedSeg.t1)} ${selectedSeg.speaker && /^ch_\d+$/.test(selectedSeg.speaker) ? channelLabel(selectedSeg.speaker) : (selectedSeg.speaker || "")}`
    : "文字起こしの行をクリックすると、ここに名前を付けられます。";
  document.querySelectorAll(".pick-status").forEach((node) => { node.textContent = selected; });
  const labeled = labeledSelection();
  document.querySelectorAll(".pick-bar [data-vp]").forEach((btn) => {
    const act = btn.dataset.vp;
    const needSel = true;
    const needLabeled = act === "hold" || act === "reassign";
    btn.disabled = (needSel && !selectedSeg) || (needLabeled && !labeled);
  });
}
function patchVoiceprint() {
  const on = !!(state && state.engine && state.engine.voiceprint);
  const vp = vpState();
  const notice = $("vp-notice");
  if (!on) {
    notice.className = "muted";
    notice.textContent = "ヘッダーの「声紋識別」を ON にすると、登録と名前付けが使えます。";
    $("vp-profiles").textContent = "";
    $("vp-suggestions").replaceChildren();
    return;
  }
  if (vp.available === false) {
    notice.className = "notice warn";
    notice.textContent = vp.reason || "声紋エンジンが使えていません。C++ ライブラリをビルドするか、隣接の onnx-embed-diarization を入れてください。";
  } else {
    notice.className = "muted";
    notice.textContent = "会議の前に 20 秒ほど登録するか、処理中の発話をクリックして名前を付けます。確定した区間は「保留にする」で声紋から外すか、「別の人にする」で付け直せます。";
  }
  renderProfiles(vp.profiles || []);
  if (enrollBusy) return;
  const suggestions = vp.suggestions || [];
  const key = JSON.stringify(suggestions);
  if (key === patchVoiceprint._suggestKey) return;
  patchVoiceprint._suggestKey = key;
  $("vp-suggestions").replaceChildren(...(suggestions.length ? [el("span", {class: "muted"}, "確認するとよい発話")] : []),
    ...suggestions.map((sg) => {
      const b = el("button", {type: "button", title: sg.why || ""}, `${clock(sg.t0)} ${sg.speaker || "？"}`);
      b.addEventListener("click", () => {
        selectedSeg = {t0: sg.t0, t1: sg.t1, speaker: sg.speaker || ""};
        if (sg.speaker && !String(sg.speaker).startsWith("spk_")) setSpeakerName(sg.speaker);
        patchPickBars();
      });
      return b;
    }));
}
function renderProfiles(profiles) {
  const key = JSON.stringify(profiles);
  if (key === renderProfiles._key) return;
  renderProfiles._key = key;
  const box = $("vp-profiles");
  if (!profiles.length) {
    box.replaceChildren("まだ登録がありません（話者あたり合計 20 秒以上を推奨）");
    return;
  }
  box.replaceChildren(el("div", {class: "muted"}, `登録 ${profiles.length} 人（暗号化して保存）`),
    ...profiles.map((p) => {
      const name = p.name || p.id;
      const b = el("button", {type: "button", class: "danger small", title: "この人の声紋を DB から完全に消します"}, "抹消");
      b.addEventListener("click", () => voiceprintDelete(p.id, name));
      return el("div", {class: "vp-profile"}, el("span", {}, `${name}（${p.samples} 本 / ${p.seconds} 秒）`), b);
    }));
}
async function voiceprintDelete(id, name) {
  if (!window.confirm(`「${name}」の声紋を抹消します。\n登録した音声の特徴量を DB ファイルからも消し、元に戻せません。`)) return;
  try {
    const r = await post("/api/voiceprint/delete", {speaker_id: id});
    $("vp-enroll-status").textContent = `「${name}」の声紋を抹消しました。`;
    renderProfiles._key = null;
    if (r && r.profiles) renderProfiles(r.profiles);
    await refresh();
  } catch (error) { showError(error); }
}
function applyVoiceprintFile(r) {
  if (!(r && r.file && fileResult)) return;
  fileResult.segments = r.file.segments;
  fileResult.turns = r.file.turns;
  if (r.file.speakers != null) fileResult.speakers = r.file.speakers;
  if (r.file.identified_segments != null) fileResult.identified_segments = r.file.identified_segments;
  showSpeakers(fileResult);
  fillTranscript($("file-transcript"), fileResult.segments, fileResult.turns || [], views.file, null);
}
async function voiceprintLabel() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  const name = speakerName() || selectedSeg.speaker;
  if (!name || String(name).startsWith("spk_")) { showError(new Error("表示名を入れてください。")); return; }
  try {
    const r = await post("/api/voiceprint/label", {t0: selectedSeg.t0, t1: selectedSeg.t1, speaker_id: name, display_name: name,
      target: selectedSeg.target});
    clearPending(selectedSeg.t0, selectedSeg.t1);
    selectedSeg.speaker = name;
    applyVoiceprintFile(r);
    liveRev = null;
    liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
  } catch (error) { showError(error); }
}
async function voiceprintReject() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  const name = speakerName() || selectedSeg.speaker;
  if (!name || String(name).startsWith("spk_")) { showError(new Error("対象の表示名を入れてください。")); return; }
  try {
    const r = await post("/api/voiceprint/reject", {t0: selectedSeg.t0, t1: selectedSeg.t1, speaker_id: name, target: selectedSeg.target});
    applyVoiceprintFile(r);
    liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
  } catch (error) { showError(error); }
}
async function voiceprintSave() {
  try {
    const r = await post("/api/voiceprint/save", {});
    $("vp-enroll-status").textContent = r.saved ? `保存しました（${r.saved}）` : "保存しました";
  } catch (error) { showError(error); }
}
async function voiceprintHold() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  try {
    const r = await post("/api/voiceprint/unlabel", {t0: selectedSeg.t0, t1: selectedSeg.t1, target: selectedSeg.target});
    markPending(selectedSeg.t0, selectedSeg.t1);
    selectedSeg.speaker = "";
    applyVoiceprintFile(r);
    liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
  } catch (error) { showError(error); }
}
async function voiceprintReassign() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  const name = speakerName() || "";
  const cur = selectedSeg.speaker || "";
  if (!name || String(name).startsWith("spk_")) { showError(new Error("別の表示名を入れてください。")); return; }
  if (name === cur) { showError(new Error("今と違う表示名を入れてください。")); return; }
  try {
    await post("/api/voiceprint/unlabel", {t0: selectedSeg.t0, t1: selectedSeg.t1, target: selectedSeg.target});
    await voiceprintLabel();
  } catch (error) { showError(error); }
}
function enrollName() {
  const name = speakerName();
  if (!name || String(name).startsWith("spk_")) throw new Error("表示名を入れてください。");
  return name;
}
async function postEnroll(blob, filename, name) {
  const body = new FormData();
  body.append("speaker_id", name);
  body.append("display_name", name);
  body.append("file", blob, filename);
  return api("/api/voiceprint/enroll", {method: "POST", headers: HEADERS, body});
}
function setEnrollProgress(left, total, text) {
  const pct = Math.max(0, Math.min(100, 100 * (total - left) / total));
  $("vp-enroll-bar").style.width = pct + "%";
  $("vp-enroll-status").textContent = text;
}
async function voiceprintEnrollFile() {
  const input = $("vp-enroll-file");
  const file = input && input.files && input.files[0];
  try {
    const name = enrollName();
    if (!file) throw new Error("登録する音声ファイルを選んでください。");
    enrollBusy = true;
    applyControls();
    setEnrollProgress(0, 1, `事前登録しています（${name}）…`);
    $("vp-enroll-progress").classList.remove("hidden");
    const r = await postEnroll(file, file.name || "enroll.wav", name);
    setEnrollProgress(0, 1, `事前登録しました（${name}${r.seconds != null ? "、" + r.seconds + " 秒" : ""}）`);
    await refresh();
  } catch (error) { showError(error); }
  finally { enrollBusy = false; applyControls(); }
}
async function voiceprintEnrollMic() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(new Error("このブラウザではマイク登録できません。WAV を選んでください。"));
    return;
  }
  try {
    const name = enrollName();
    enrollBusy = true;
    enrollCancel = false;
    applyControls();
    $("vp-enroll-progress").classList.remove("hidden");
    enrollStream = await navigator.mediaDevices.getUserMedia({audio: true});
    enrollRecorder = new MediaRecorder(enrollStream);
    const chunks = [];
    enrollRecorder.ondataavailable = (ev) => { if (ev.data && ev.data.size) chunks.push(ev.data); };
    const stopped = new Promise((resolve, reject) => {
      enrollRecorder.onstop = () => resolve();
      enrollRecorder.onerror = () => reject(new Error("録音に失敗しました。"));
    });
    enrollRecorder.start();
    const total = 20;
    for (let left = total; left > 0; left--) {
      if (enrollCancel) throw new Error("登録を中止しました。");
      setEnrollProgress(left - 1, total, `マイク登録中… 残り ${left} 秒（${name}）`);
      await new Promise((done) => setTimeout(done, 1000));
    }
    if (enrollRecorder.state === "recording") enrollRecorder.stop();
    await stopped;
    if (enrollCancel) throw new Error("登録を中止しました。");
    const blob = new Blob(chunks, {type: enrollRecorder.mimeType || "audio/webm"});
    const r = await postEnroll(blob, "enroll.webm", name);
    setEnrollProgress(0, total, `事前登録しました（${name}${r.seconds != null ? "、" + r.seconds + " 秒" : ""}）`);
    await refresh();
  } catch (error) { showError(error); }
  finally {
    if (enrollRecorder && enrollRecorder.state === "recording") {
      try { enrollRecorder.stop(); } catch (e) { /* 無視 */ }
    }
    if (enrollStream) enrollStream.getTracks().forEach((t) => t.stop());
    enrollRecorder = null;
    enrollStream = null;
    enrollBusy = false;
    enrollCancel = false;
    applyControls();
  }
}
function voiceprintEnrollCancel() {
  enrollCancel = true;
  if (enrollRecorder && enrollRecorder.state === "recording") {
    try { enrollRecorder.stop(); } catch (e) { /* 無視 */ }
  }
}
$("vp-enroll-file-btn").addEventListener("click", () => voiceprintEnrollFile());
$("vp-enroll-mic-btn").addEventListener("click", () => voiceprintEnrollMic());
$("vp-enroll-cancel").addEventListener("click", () => voiceprintEnrollCancel());
$("vp-save").addEventListener("click", () => voiceprintSave());
document.querySelectorAll(".pick-bar").forEach((bar) => {
  bar.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-vp]");
    if (!btn) return;
    const act = btn.dataset.vp;
    if (act === "label") voiceprintLabel();
    else if (act === "reject") voiceprintReject();
    else if (act === "hold") voiceprintHold();
    else if (act === "reassign") voiceprintReassign();
  });
});
// ---- 確定文をその場で直す（直した語は用語に追加） ----
let noticeTimer = null;
function showNotice(text, actionLabel, action) {
  const box = $("notice-toast");
  box.replaceChildren(el("span", {}, text));
  if (actionLabel && action) {
    const b = el("button", {type: "button"}, actionLabel);
    b.addEventListener("click", () => { box.classList.add("hidden"); action(); });
    box.append(b);
  }
  box.classList.remove("hidden");
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => box.classList.add("hidden"), 10000);
}
function endEdit(box) {
  delete box.dataset.editing;
  box._rowCache = null; // the editor changed the row's element: build it again
  box._sig = null;      // ... and the whole box, even if no line changed
  const pending = box._pending;
  box._pending = null;
  // redraw from the current state (renders deferred while editing are stale
  // once the edit is saved)
  if (box.id === "file-transcript" && fileResult) fillTranscript(box, fileResult.segments, fileResult.turns || [], views.file, null);
  else if (box.id === "live-transcript") renderLiveTranscript(null);
  else if (pending) fillTranscript(box, ...pending);
}
function startEdit(box, row) {
  if (!row || box.dataset.editing === "1") return;
  let parts;
  try { parts = JSON.parse(row.dataset.parts || "[]"); } catch (e) { parts = []; }
  if (!parts.length) return;
  box.dataset.editing = "1";
  const learn = el("input", {type: "checkbox", checked: ""});
  const areas = parts.map((p) => {
    const ta = el("textarea", {rows: String(Math.min(6, Math.max(1, Math.ceil(p.text.length / 60)))), "aria-label": "直した文"});
    ta.value = p.text;
    return ta;
  });
  const save = el("button", {type: "button", class: "primary"}, "保存");
  const cancel = el("button", {type: "button"}, "取り消す");
  const editor = el("div", {class: "editor"}, ...areas,
    el("div", {class: "row"}, save, cancel,
      el("label", {class: "muted", title: "漢字・カタカナ・英数字の語で、直した部分を含むものを用語に追加します"}, learn, " 直した語を用語に追加"),
      el("span", {class: "muted"}, "Enter で保存・Esc で取り消し（改行は Shift+Enter）")));
  row.querySelectorAll(".txt, .seg-tail, .sugg-list, .dropped").forEach((n) => n.remove());
  (row.querySelector(".seg-body") || row).append(editor);
  areas[0].focus();
  const done = () => endEdit(box);
  cancel.addEventListener("click", done);
  const submit = async () => {
    save.disabled = true;
    const added = [];
    let changed = 0;
    try {
      for (let i = 0; i < parts.length; i++) {
        const text = areas[i].value.trim();
        if (!text || text === parts[i].text) continue;
        const r = await post("/api/segment/edit", {t0: parts[i].t0, t1: parts[i].t1, text, learn: learn.checked,
          target: box.id === "live-transcript" ? "live" : "file"});
        changed++;
        added.push(...(r.added || []));
        if (r.file) applyVoiceprintFile(r);
        hwState = r;
      }
    } catch (error) { showError(error); save.disabled = false; return; }
    hwRender();
    liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    done();
    refresh();
    if (!changed) return;
    if (added.length) {
      showNotice(`直しました。${added.map((t) => "「" + t + "」").join("")}を用語に追加しました（次の確定から効きます）。`,
        "用語は取り消す", () => hwSet([...(hwState.terms || []), ...(hwState.rejected || [])].filter((t) => !added.includes(t))));
    } else {
      showNotice("直しました。");
    }
  };
  save.addEventListener("click", submit);
  editor.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { event.preventDefault(); done(); }
    else if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); submit(); }
  });
}

// ---- 話者を直す・用語をその場で足す（docs/REALTIME_FEEDBACK.md） ----
let fbSpeakers = [];
function fbStatus(text) { document.querySelectorAll(".fb-status").forEach((n) => { n.textContent = text || ""; }); }
function selectedEngineId() {
  if (!selectedSeg) return "";
  if (selectedSeg.eid) return selectedSeg.eid;
  const hit = fbSpeakers.find((x) => x.label === selectedSeg.speaker || x.name === selectedSeg.speaker || x.id === selectedSeg.speaker);
  return hit ? hit.id : "";
}
// input_mode=separate: the speaker is the microphone (ch_0, ch_1, ...;
// docs/MULTICHANNEL_PLAN.md). Shown as マイク 1, 2, ... until named.
function channelLabel(id) {
  const m = /^ch_(\d+)$/.exec(String(id || ""));
  return m ? `マイク ${Number(m[1]) + 1}` : "";
}
function channelSpeakers() {
  return fbSpeakers.length > 0 && fbSpeakers.every((x) => /^ch_\d+$/.test(x.id));
}
function fbLabel(x) {
  const m = Math.floor((x.seconds || 0) / 60), sec = Math.round((x.seconds || 0) % 60);
  return `${x.name || channelLabel(x.id) || x.label || x.id}（${m}:${String(sec).padStart(2, "0")}）`;
}
function patchFeedback() {
  const eid = selectedEngineId();
  const others = fbSpeakers.filter((x) => x.id !== eid);
  document.querySelectorAll(".fb-move").forEach((sel) => {
    const keep = sel.value;
    sel.replaceChildren(el("option", {value: ""}, "新しい人にする"), ...others.map((x) => el("option", {value: x.id}, fbLabel(x) + " の行にする")));
    if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
  });
  document.querySelectorAll(".fb-merge").forEach((sel) => {
    const keep = sel.value;
    sel.replaceChildren(...others.map((x) => el("option", {value: x.id}, fbLabel(x) + " と同じ人")));
    if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
  });
  const me = fbSpeakers.find((x) => x.id === eid);
  document.querySelectorAll(".fb-name").forEach((field) => {
    if (document.activeElement !== field) field.value = me ? (me.name || "") : "";
  });
  const noSel = !selectedSeg || !eid;
  // speakers = microphones: a line cannot move to another microphone, and two
  // microphones are never one person; only the name can change
  const channels = channelSpeakers();
  const relabelBox = $("file-relabel-box"); // re-clustering does not apply to microphones
  if (relabelBox) relabelBox.classList.toggle("hidden", channels);
  document.querySelectorAll(".fb-move, .fb-merge").forEach((sel) => {
    const row = sel.closest(".row");
    if (row) row.classList.toggle("hidden", channels);
  });
  document.querySelectorAll("[data-fb]").forEach((btn) => {
    const act = btn.dataset.fb;
    btn.disabled = noSel || (act === "merge" && !others.length);
  });
  document.querySelectorAll(".fb-speakers").forEach((n) => {
    n.textContent = !fbSpeakers.length ? ""
      : (channels ? "話者ごとのマイクで分けています（移す・まとめるは不要）。名前だけ付けられます。話者: " : "話者: ")
        + fbSpeakers.map(fbLabel).join("、");
  });
}
// a saved transcript opened again: its speakers are its lines' (the engine
// does not know them)
function savedSpeakers() {
  const by = new Map();
  for (const sg of (fileResult && fileResult.segments) || []) {
    const id = sg.engine_speaker || sg.speaker;
    if (!id) continue;
    const x = by.get(id) || {id, label: sg.speaker || id, name: sg.speaker_name || "", seconds: 0, pieces: 0};
    x.seconds += Math.max(0, (sg.end || 0) - (sg.start || 0));
    x.pieces += 1;
    by.set(id, x);
  }
  return [...by.values()];
}
async function refreshSpeakers() {
  if (selectedSeg && selectedSeg.target === "file" && fileResult && fileResult.reopened) {
    fbSpeakers = savedSpeakers();
    patchFeedback();
    return;
  }
  try {
    const r = await api("/api/speakers");
    fbSpeakers = r.speakers || [];
  } catch (e) { fbSpeakers = []; }
  patchFeedback();
}
async function chooseHomophone(button) {
  let text = button.dataset.text || "";
  if (button.dataset.other) {
    text = (window.prompt("表記を入力してください（候補に無い表記）", "") || "").trim();
    if (!text) return;
  }
  try {
    const r = await post("/api/homophone/choose", {id: Number(button.dataset.homo), text,
      target: button.closest("#live-transcript") ? "live" : "file"});
    afterFeedback(r, r.auto ? `「${text}」にしました。同じ読みの ${r.auto} か所も自動で確定しました。` : `「${text}」にしました。`);
    if (r.auto) showNotice(`「${text}」を選んだ結果、ほか ${r.auto} か所も確定しました。`);
  } catch (error) { showError(error); }
}
function afterFeedback(r, message) {
  if (r && r.speakers) fbSpeakers = r.speakers;
  if (r && r.file) applyVoiceprintFile(r);
  liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
  patchFeedback();
  fbStatus(message);
  refresh();
}
async function feedbackAction(act, bar) {
  const eid = selectedEngineId();
  if (!selectedSeg || !eid) { showError(new Error("先に文字起こしの行をクリックしてください。")); return; }
  try {
    if (act === "rename") {
      const name = (bar.querySelector(".fb-name").value || "").trim();
      const r = await post("/api/speaker/rename", {id: eid, name, target: selectedSeg.target});
      afterFeedback(r, name ? `この話者を「${name}」と表示します。` : "名前を外しました。");
    } else if (act === "move") {
      const into = bar.querySelector(".fb-move").value;
      const r = await post("/api/speaker/move", {t0: selectedSeg.t0, t1: selectedSeg.t1, into, target: selectedSeg.target});
      selectedSeg.eid = r.speaker || "";
      afterFeedback(r, into ? "この行を移しました。" : "この行を新しい人にしました。");
    } else if (act === "merge") {
      const into = bar.querySelector(".fb-merge").value;
      const target = fbSpeakers.find((x) => x.id === into);
      const me = fbSpeakers.find((x) => x.id === eid);
      const r = await post("/api/speaker/merge", {from: eid, into, target: selectedSeg.target});
      selectedSeg.eid = into;
      afterFeedback(r, `${me ? (me.label || me.id) : eid} の ${me ? me.pieces : ""} 区間を ${target ? (target.label || target.id) : into} にまとめました。`);
    }
  } catch (error) { showError(error); }
}
document.querySelectorAll(".pick-bar").forEach((bar) => {
  bar.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-fb]");
    if (btn) feedbackAction(btn.dataset.fb, bar);
  });
  bar.querySelectorAll(".fb-name").forEach((field) => field.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); feedbackAction("rename", bar); }
  }));
});

let hwState = {terms: []};
function hwRender() {
  const st = hwState || {};
  const terms = st.terms || [], rejected = st.rejected || [];
  document.querySelectorAll(".hw-list").forEach((list) => {
    list.replaceChildren(
      ...terms.map((t) => el("span", {class: "chip" + (st.pending ? " pending" : "")}, t,
        el("button", {type: "button", "data-hw-remove": t, title: `「${t}」を外す`, "aria-label": `${t} を外す`}, "×"))),
      ...rejected.map((t) => el("span", {class: "chip rejected", title: "モデルが書けない文字を含むため使えません"}, t,
        el("button", {type: "button", "data-hw-remove": t, "aria-label": `${t} を外す`}, "×"))));
  });
  let msg;
  if (st.available === false) msg = "C++ エンジンでだけ使えます。";
  else if (st.pending) msg = "準備しています（初回だけ数秒）。終わるまでの確定には効きません。";
  else if (st.active) msg = `${terms.length} 語が効いています（次の確定から）。`;
  else msg = null;
  if (rejected.length) msg = (msg ? msg + " " : "") + `${rejected.length} 語はモデルが書けない文字を含むため使えません。`;
  if (msg) document.querySelectorAll(".hw-status").forEach((n) => { n.textContent = msg; });
  if (st.pending) { clearTimeout(hwRender.timer); hwRender.timer = setTimeout(hwLoad, 1000); }
}
async function hwLoad() {
  try { hwState = await api("/api/hotwords"); } catch (e) { return; }
  hwRender();
}
async function hwSet(terms) {
  try { hwState = await post("/api/hotwords", {terms}); hwRender(); } catch (error) { showError(error); }
}
function hotwordAdd(words) {
  const now = [...(hwState.terms || []), ...(hwState.rejected || [])];
  const add = words.flatMap((w) => String(w).split(/[、,，\n]/)).map((w) => w.trim()).filter((w) => w && !now.includes(w));
  if (!add.length) return;
  hwSet([...now, ...add]);
}
document.querySelectorAll(".hw-panel").forEach((panel) => {
  const input = panel.querySelector(".hw-input");
  const add = () => { hotwordAdd([input.value]); input.value = ""; };
  panel.querySelector(".hw-add").addEventListener("click", add);
  input.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); add(); } });
  panel.addEventListener("click", (event) => {
    const rm = event.target.closest("[data-hw-remove]");
    if (!rm) return;
    const t = rm.dataset.hwRemove;
    hwSet([...(hwState.terms || []), ...(hwState.rejected || [])].filter((x) => x !== t));
  });
});
hwLoad();
patchFeedback();
setInterval(() => { if (liveSnap && liveSnap.state === "running") refreshSpeakers(); }, 5000);

// ---- テキスト処理（正文化 / 文脈補正 / 語の再投入 / 欠落ガード） ----
const TP_IDS = {seibunka: "tp-seibunka", correction: "tp-correction", session_terms: "tp-session", deletion_guard: "tp-guard",
  other_languages: "tp-langs", speaker_ask: "tp-ask"};
function patchTextproc(eng, busy) {
  const opts = eng.text_options || {};
  const tp = eng.textproc || {};
  const switchable = !!eng.text_options_switchable;
  for (const [key, id] of Object.entries(TP_IDS)) {
    const box = $(id);
    if (!box) continue;
    if (document.activeElement !== box && key in opts) box.checked = !!opts[key];
    box.disabled = !switchable || !!busy || !!eng.loading;
  }
  const sel = $("tp-input-mode");
  if (sel) {
    if (document.activeElement !== sel && opts.input_mode) sel.value = opts.input_mode;
    sel.disabled = !switchable || !!busy || !!eng.loading;
  }
  const status = $("tp-status");
  if (!status) return;
  if (eng.loading) { status.textContent = "読み込み中…"; return; }
  if (!switchable) { status.textContent = "このエンジンはテキスト処理に対応していません。"; return; }
  const scorer = {ngram: "文字 n-gram", "ngram+ranker": "文字 n-gram＋BiGRU", llm: "LLM"}[tp.seibunka_scorer || ""];
  const running = [["seibunka", scorer ? `正文化（${scorer}）` : "正文化"],
                   ["correction", tp.correction_scorer === "llm" ? "文脈補正（LLM: llm-jp-3-150m）" : "文脈補正（文字 n-gram）"]]
    .filter(([k]) => tp[k]).map(([, n]) => n);
  if (tp.deletion_guard) running.push("欠落ガード");
  if ((tp.languages || []).length) running.push("他の言語（" + tp.languages.join("・") + "）");
  if (opts.other_languages && !(tp.languages || []).length) running.push("他の言語のモデルが models/ にありません");
  if (tp.speaker_ask) running.push("話者の問い合わせ");
  const wanted = [["seibunka", "正文化"], ["correction", "文脈補正"]].filter(([k]) => opts[k] && !tp[k]).map(([, n]) => n);
  let text = running.length ? "動作中: " + running.join("・") : "テキスト処理は動いていません。";
  if (wanted.length) {
    text += tp.native === false
      ? `（${wanted.join("・")}は C++ エンジンのときだけ使えます）`
      : `（${wanted.join("・")}を使えません: 正文化は models/seibunka/kana_kanji.tsv、文脈補正は configs/seibunka_ngram.bin を確認してください）`;
  }
  status.textContent = text;
  status.className = wanted.length ? "warn" : "muted";
}
Object.entries(TP_IDS).forEach(([, id]) => {
  const box = $(id);
  if (!box) return;
  box.addEventListener("change", async () => {
    const body = {};
    for (const [key, other] of Object.entries(TP_IDS)) body[key] = $(other).checked;
    if (id === "tp-session" && box.checked) { body.correction = true; $("tp-correction").checked = true; }
    if (id === "tp-correction" && !box.checked) { body.session_terms = false; $("tp-session").checked = false; }
    Object.values(TP_IDS).forEach((x) => { $(x).disabled = true; });
    try { await post("/api/textproc", body); } catch (error) { showError(error); }
    refresh();
  });
});
if ($("tp-input-mode")) $("tp-input-mode").addEventListener("change", async () => {
  const sel = $("tp-input-mode");
  sel.disabled = true;
  try { await post("/api/textproc", {input_mode: sel.value}); } catch (error) { showError(error); }
  refresh();
});
// 話者ごとのマイク: チャンネルごとの音量と、自動判定の結果
const INPUT_MODE_LABEL = {separate: "話者ごとのマイク（話者 = チャンネル）", array: "近いマイクの音源分離（話者は声で）", mix: "混合（1 チャンネル）"};
function renderChannelLevels(levels, input) {
  const box = $("channel-meters");
  if (!box) return;
  if (!levels || levels.length < 2) { box.classList.add("hidden"); box.innerHTML = ""; return; }
  box.classList.remove("hidden");
  const pos = (db) => Math.max(0, Math.min(100, (db + 60) / 60 * 100));
  if (box.children.length !== levels.length + 1) {
    box.innerHTML = levels.map((_, k) => `<div class="row ch-row"><span class="muted ch-label">ch ${k}</span>`
      + `<div class="meter ch-meter"><div class="rms"></div><div class="peak"></div></div></div>`).join("")
      + `<div class="muted ch-mode"></div>`;
  }
  levels.forEach((lv, k) => {
    const m = box.children[k].querySelector(".meter");
    m.querySelector(".rms").style.width = pos(lv.rms_dbfs) + "%";
    m.querySelector(".peak").style.left = "calc(" + pos(lv.peak_dbfs) + "% - 3px)";
    m.classList.toggle("hot", lv.peak_dbfs > -1);
  });
  const mode = box.querySelector(".ch-mode");
  if (!input || !input.mode) mode.textContent = `${levels.length} チャンネル: 自動判定中（最初の約 3 秒の発話を聞いています）`;
  else mode.textContent = `${levels.length} チャンネル: ${INPUT_MODE_LABEL[input.mode] || input.mode}`
    + (input.level_diff_db ? `（音量差 ${input.level_diff_db.toFixed(1)} dB・到着の差 ${(input.lag_ms || 0).toFixed(1)} ms）` : "");
}
document.querySelectorAll(".opt-sugg").forEach((box) => {
  box.checked = showSuggestions;
  box.addEventListener("change", () => {
    showSuggestions = box.checked;
    try { localStorage.setItem("show-suggestions", showSuggestions ? "1" : "0"); } catch (e) { /* ignore */ }
    document.querySelectorAll(".opt-sugg").forEach((o) => { o.checked = showSuggestions; });
    if (fileResult) fillTranscript($("file-transcript"), fileResult.segments, fileResult.turns || [], views.file, null);
    else if (filePreview.job) drawFilePreview(filePreview.job);
    if (liveSegs.length || liveTurns.length) renderLiveTranscript(null);
  });
});
document.querySelectorAll(".textmode").forEach((group) => {
  group.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    textModes[group.dataset.target] = button.dataset.mode;
    group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === button));
    if (group.dataset.target === "file" && fileResult) {
      fillTranscript($("file-transcript"), fileResult.segments, fileResult.turns || [], views.file, null);
    }
    if (group.dataset.target === "live" && (liveSegs.length || liveTurns.length)) renderLiveTranscript(null);
  });
});
// ---- 保存 / コピー（表示中の正文 / 原文で） ----
// TXT / SRT / copy of what a tab shows (file result, or the realtime
// transcript — also while it runs: the finals so far, without the 途中 lines)
function transcriptRows(target) {
  if (target === "live") return views.live === "turns" ? liveTurns : liveSegs;
  if (!fileResult) return [];
  return views.file === "turns" ? (fileResult.turns || []) : (fileResult.segments || []);
}
function exportLines(target) {
  const mode = textModes[target];
  return transcriptRows(target).map((r) => ({start: r.start, end: r.end, speaker: r.speaker_name || r.speaker || "", text: shownText(r, mode)}))
    .filter((r) => r.text);
}
function fileLines() { return exportLines("file"); }
function srtTime(sec) {
  const ms = Math.max(0, Math.round(sec * 1000));
  const p = (n, w) => String(n).padStart(w, "0");
  return `${p(Math.floor(ms / 3600000), 2)}:${p(Math.floor(ms / 60000) % 60, 2)}:${p(Math.floor(ms / 1000) % 60, 2)},${p(ms % 1000, 3)}`;
}
function saveText(name, text) {
  const url = URL.createObjectURL(new Blob(["\ufeff" + text], {type: "text/plain;charset=utf-8"}));
  const a = el("a", {href: url, download: name});
  document.body.append(a); a.click();
  // removed a moment later: taken out at once, Chromium can drop the name
  setTimeout(() => { a.remove(); URL.revokeObjectURL(url); }, 1000);
}
let liveStartedAt = null; // when the shown realtime transcript began (its file name)
function stamp(d) {
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
}
function baseName(target = "file") {
  const raw = textModes[target] === "raw" ? "_原文" : "";
  if (target === "live") return "リアルタイム_" + stamp(liveStartedAt || new Date()) + raw;
  const n = (state && state.file && state.file.name) || "transcript";
  return n.replace(/\.[^.]+$/, "") + raw;
}
function exportTxt(target) {
  const lines = exportLines(target);
  if (!lines.length) return showError(new Error("保存する文字起こしがありません。"));
  saveText(baseName(target) + ".txt", lines.map((r) => `[${clock(r.start)}] ${r.speaker ? r.speaker + ": " : ""}${r.text}`).join("\n") + "\n");
}
function exportSrt(target) {
  const lines = exportLines(target);
  if (!lines.length) return showError(new Error("保存する文字起こしがありません。"));
  saveText(baseName(target) + ".srt", lines.map((r, i) =>
    `${i + 1}\n${srtTime(r.start)} --> ${srtTime(r.end)}\n${r.speaker ? "[" + r.speaker + "] " : ""}${r.text}\n`).join("\n"));
}
async function exportCopy(target, button) {
  const text = exportLines(target).map((r) => (r.speaker ? r.speaker + ": " : "") + r.text).join("\n");
  if (!text) return showError(new Error("コピーする文字起こしがありません。"));
  try { await navigator.clipboard.writeText(text); button.textContent = "コピーしました"; }
  catch (error) { showError(error); }
  setTimeout(() => { button.textContent = "コピー"; }, 1500);
}
for (const target of ["file", "live"]) {
  $(target + "-dl-txt").addEventListener("click", () => exportTxt(target));
  $(target + "-dl-srt").addEventListener("click", () => exportSrt(target));
  $(target + "-copy").addEventListener("click", (e) => exportCopy(target, e.currentTarget));
}
document.querySelectorAll(".view").forEach((group) => {
  group.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    views[group.dataset.target] = button.dataset.mode;
    group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === button));
    if (group.dataset.target === "file" && fileResult) {
      fillTranscript($("file-transcript"), fileResult.segments, fileResult.turns || [], views.file, null);
    }
    if (group.dataset.target === "live" && (liveSegs.length || liveTurns.length)) renderLiveTranscript(null);
  });
});
const TURN_FIELDS = [
  ["max_gap_seconds", "number", "同じ話者でも、この無音（秒）をはさんだら分ける（0 で分けない）", "0.5"],
  ["max_turn_seconds", "number", "発話の最大の長さ（秒、0 で区切らない）", "5"],
  ["merge_unknown", "flag", "話者なしの区間もまとめる"],
  ["absorb_backchannel", "flag", "他の話者の短い相槌をまたいで続ける"],
  ["backchannel_seconds", "number", "相槌とみなす長さ（秒）", "0.1"],
];
function turnSummary(o) {
  const rules = [];
  if (o.max_gap_seconds > 0) rules.push(`無音 ${o.max_gap_seconds} 秒`);
  if (o.max_turn_seconds > 0) rules.push(`長さ ${o.max_turn_seconds} 秒`);
  let text = rules.length ? `発話は、同じ話者が続く区間を 1 つにまとめたもの（${rules.join("・")}で区切る`
    : "発話は、同じ話者が続く区間をすべて 1 つにまとめたもの（";
  if (o.merge_unknown) text += "。話者なしもまとめる";
  if (o.absorb_backchannel) text += `。${o.backchannel_seconds} 秒以下の相槌はまたぐ`;
  return text + "）。";
}
function turnForm() {
  const box = el("details", {class: "turn-settings"}, el("summary", {}, "まとめ方を変える"));
  const row = el("div", {class: "row"});
  for (const [name, kind, label, step] of TURN_FIELDS) {
    row.append(kind === "flag"
      ? el("label", {class: "row"}, el("input", {type: "checkbox", name}), label)
      : el("label", {class: "row"}, label, el("input", {type: "number", name, min: "0", max: "3600", step})));
  }
  const apply = el("button", {class: "primary", type: "button"}, "適用");
  const reset = el("button", {type: "button"}, "既定に戻す");
  apply.addEventListener("click", () => applyTurnOptions(() => readTurnForm(box)));
  reset.addEventListener("click", () => applyTurnOptions(() => turnDefaults));
  row.append(apply, reset);
  box.append(row, el("p", {class: "muted"}, "元の区間は変えずに、発話だけを作り直します（ファイルの結果・止めたリアルタイム・録音中のどれにも効きます）。"));
  return box;
}
function readTurnForm(box) {
  const values = {};
  for (const [name, kind] of TURN_FIELDS) {
    const input = box.querySelector(`[name="${name}"]`);
    if (kind === "flag") values[name] = input.checked;
    else {
      const number = Number(input.value);
      if (input.value.trim() === "" || !Number.isFinite(number)) throw new Error("数を入れてください: " + name);
      values[name] = number;
    }
  }
  return values;
}
function fillTurnForm(box, o) {
  for (const [name, kind] of TURN_FIELDS) {
    const input = box.querySelector(`[name="${name}"]`);
    if (kind === "flag") input.checked = !!o[name]; else input.value = String(o[name]);
  }
}
document.querySelectorAll(".turn-settings-slot").forEach((slot) => slot.replaceWith(turnForm()));
function showTurnOptions(options, defaults) {
  if (defaults) turnDefaults = defaults;
  if (!options || JSON.stringify(options) === JSON.stringify(turnOptions)) return;
  const first = turnOptions === null;
  turnOptions = options;
  document.querySelectorAll(".turn-settings").forEach((box) => fillTurnForm(box, options));
  document.querySelectorAll(".turn-summary").forEach((span) => { span.textContent = turnSummary(options); });
  if (!first) redoTurns();
}
function redoTurns() {
  $("file-result").dataset.shown = "";
  liveTurns = []; liveTurnStable = 0; turnGeneration += 1;
  refresh();
}
async function applyTurnOptions(read) {
  try {
    const values = read();
    if (!values) return;
    const result = await post("/api/turns/options", values);
    showTurnOptions(result.turn_options, null);
  } catch (error) { showError(error); }
}
function card(label, value, tone) {
  return el("div", {class: "card"}, el("div", {class: "label"}, label), el("div", {class: "value" + (tone ? " " + tone : "")}, value));
}
function stagesTable(table, stages) {
  if (!stages) { table.replaceChildren(); return; }
  const names = {audio: "処理した音声", total: "処理の合計", asr: "ASR（文字起こし）", asr_calls: "ASR の回数",
    diarize: "話者分離", diarize_wait: "話者分離の待ち", vad: "VAD", condition: "前処理", polish: "整形（句読点など）",
    segment: "切り出し", slices: "切片の数", partial: "途中表示（partial）", partial_calls: "途中表示の回数",
    rtf: "RTF（処理 / 音声）"};
  table.replaceChildren(...Object.entries(names).filter(([k]) => k in stages).map(([k, label]) =>
    el("tr", {}, el("th", {}, label), el("td", {class: "num"}, String(stages[k])))));
}
function warningsBox(box, warnings) {
  box.replaceChildren(...(warnings || []).map((w) => el("div", {class: "notice warn"}, w)));
}
// A running file is shown as the engine gives it: the finals so far and the
// open partial, at every poll (~4 Hz). Typing it out at a reading pace was
// tried and dropped on the target PC (docs/real_machine/VERIFY_20261117_*.md):
// there the engine runs ~5x real time, so a paced view either fell behind
// and dumped a minute of text at once, or rewrote the transcript when the
// job ended. filePreview keeps the last job so a view switch can redraw it.
const filePreview = {job: null};
function clearFilePreview() { filePreview.job = null; }
function drawFilePreview(job) {
  if (!job) return;
  const segs = job.segments || [];
  const turns = job.turns || [];
  const partial = (job.partials && job.partials.length) ? job.partials
    : (job.partial_text || (job.partial && job.partial.text) || "");
  const box = $("file-transcript");
  if (views.file === "turns") {
    fillTranscript(box, segs, turns, "turns", turns.length ? turns.length - 1 : null, partial);
  } else {
    fillTranscript(box, segs, turns, "segments", null, partial);
  }
}
function renderFilePreview(job) {
  filePreview.job = job;
  drawFilePreview(job);
  const segs = job.segments || [];
  const partial = job.partial_text || "";
  const n = segs.length;
  const pos = job.duration_seconds
    ? `・${fmtSec(job.position_seconds)} / ${fmtSec(job.duration_seconds)}（${Math.floor(100 * job.position_seconds / job.duration_seconds)}%）`
    : "";
  const what = job.stopping ? "を止めています" : job.paused ? "を一時停止中" : "を処理中";
  $("file-status").textContent =
    `${job.name} ${what}… ${fmtSec(job.elapsed_seconds)}` + pos +
    (n ? `（確定 ${n} 区間）` : "") +
    (partial ? "・途中テキストあり" : "");
  const ids = identificationCounts(segs);
  $("file-cards").replaceChildren(
    card("経過", fmtSec(job.elapsed_seconds)),
    card("位置", job.duration_seconds ? `${fmtSec(job.position_seconds)} / ${fmtSec(job.duration_seconds)}` : "–"),
    card("話者", (ids.speakers || 0) + " 人"),
    card("声紋で確定", (ids.identified_segments || 0) + " 区間"),
    ...latencyCards(job.latency));
}
function renderFile(st) {
  const job = st.file;
  if (!job) return;
  if (job.state === "running") {
    fileCleared = false;
    renderFilePreview(job);
    return;
  }
  if (job.state === "failed") { $("file-status").textContent = "失敗: " + job.error; return; }
  if (job.state === "cancelled") {
    if ($("file-result").dataset.shown !== "cancelled:" + job.name + job.error) {
      $("file-result").dataset.shown = "cancelled:" + job.name + job.error;
      $("file-status").textContent = job.error || `${job.name} を取り消しました。`;
      fileResult = null;
      clearFilePreview();
      $("file-transcript").replaceChildren(el("span", {class: "muted"}, "取り消しました。"));
      $("file-cards").replaceChildren();
    }
    return;
  }
  if (fileCleared) return;
  const r = job.result;
  if (!r || $("file-result").dataset.shown === r.started_at + r.name) return;
  $("file-result").dataset.shown = r.started_at + r.name;
  $("file-status").textContent = r.reopened ? `保存した文字起こし「${job.name}」を開いています（直した内容は自動で保存されます）。`
    : r.stopped
    ? `${job.name} を途中で停止しました（${fmtSec(r.audio_seconds)} / ${fmtSec(r.total_audio_seconds)} を処理）。`
    : `${job.name} の処理が終わりました。` + (r.session_id ? "（文字起こしと音声を保存しました。「履歴」から次回も開けます）" : "");
  const fileCards = r.reopened ? [
    card("音声の長さ", r.audio_seconds ? fmtSec(r.audio_seconds) : "（なし）"),
    card("区間", String((r.segments || []).length)),
    card("話者", (r.speakers != null ? r.speakers : 0) + " 人")] : [
    card("音声の長さ", fmtSec(r.audio_seconds)),
    card("RTF", r.rtf.toFixed(2), r.rtf <= 1 ? "" : "warn"),
    card("話者", (r.speakers != null ? r.speakers : 0) + " 人"),
    card("声紋で確定", (r.identified_segments || 0) + " 区間"),
    ...latencyCards(r.latency)];
  loadSessions();
  $("file-cards").replaceChildren(...fileCards);
  warningsBox($("file-warnings"), r.warnings);
  stagesTable($("file-stages"), Object.assign({processing: r.processing_seconds, device: r.asr_device}, r.stages || {}));
  fileResult = r;
  showSpeakers(r);
  $("file-relabel-status").textContent = "";
  clearFilePreview();
  fillTranscript($("file-transcript"), r.segments, r.turns || [], views.file, null);
}

function micDevice() { const v = $("mic-device").value; return v === "" ? null : Number(v); }
$("mictest").addEventListener("click", async () => {
  try {
    if (state && state.busy === "mictest") await post("/api/mictest/stop");
    else await post("/api/mictest/start", {device: micDevice()});
  } catch (error) { showError(error); }
  refresh(); pollLive();
});
$("live-start").addEventListener("click", async () => {
  try {
    await post("/api/live/start", {device: micDevice(), record: $("live-record").checked});
    liveNext = 0; liveFinal = null; liveRev = null; liveCleared = false; liveStartedAt = new Date();
    liveSegs = []; liveTurns = []; liveTurnStable = 0;
    $("live-transcript").replaceChildren();
    $("live-verdict").replaceChildren();
    $("live-recording").replaceChildren();
  } catch (error) { showError(error); }
  refresh(); pollLive();
});
$("live-clear").addEventListener("click", () => {
  if (state && state.busy === "live") {
    showError(new Error("処理中は結果を消せません。"));
    return;
  }
  liveCleared = true;
  liveSegs = []; liveTurns = []; liveTurnStable = 0; liveNext = 0;
  liveFinal = true;
  selectedSeg = null;
  $("live-transcript").replaceChildren(el("span", {class: "muted"}, "結果を消しました。"));
  $("live-cards").replaceChildren();
  $("live-verdict").replaceChildren();
  $("live-recording").replaceChildren();
  $("live-status").textContent = "結果を消しました。";
  applyControls();
});
$("live-pause").addEventListener("click", async () => {
  const paused = $("live-pause").dataset.paused === "1";
  try { await post(paused ? "/api/live/resume" : "/api/live/pause"); } catch (error) { showError(error); }
});
$("live-stop").addEventListener("click", async () => {
  try { await post("/api/live/stop"); } catch (error) { showError(error); }
  refresh();
});
function identificationCounts(segments) {
  const segs = segments || [];
  const speakers = new Set(segs.map((s) => s.speaker).filter(Boolean));
  const identified = segs.filter((s) => s.speaker_enrolled || s.speaker_status === "identified");
  const ids = new Set(identified.map((s) => s.speaker).filter(Boolean));
  return {speakers: speakers.size, identified_segments: identified.length, identified_speakers: ids.size};
}
function renderLevel(level) {
  const meter = $("meter");
  if (!level) {
    meter.querySelector(".rms").style.width = "0";
    meter.querySelector(".peak").style.left = "0";
    $("meter-text").textContent = "-- dB";
    $("meter-warning").textContent = "";
    $("meter-warning").classList.remove("warn-on");
    quietSince = null; levelSince = null;
    return;
  }
  levelSince = levelSince || Date.now();
  const pos = (db) => Math.max(0, Math.min(100, (db + 60) / 60 * 100));
  meter.querySelector(".rms").style.width = pos(level.rms_dbfs) + "%";
  meter.querySelector(".peak").style.left = "calc(" + pos(level.peak_dbfs) + "% - 3px)";
  meter.classList.toggle("hot", level.peak_dbfs > -1);
  const fmt = (v) => String(Math.max(-99, Math.round(v))).padStart(3, "\u2007"); // fixed width: no reflow
  $("meter-text").textContent = `${fmt(level.rms_dbfs)} / ${fmt(level.peak_dbfs)} dB`;
  $("meter-text").title = `RMS ${level.rms_dbfs.toFixed(1)} / ピーク ${level.peak_dbfs.toFixed(1)} dBFS`;
  const warn = $("meter-warning");
  const now = Date.now();
  let message = null;
  if (level.age_seconds === null ? now - levelSince > 2000 : level.age_seconds > 1.5) message = "マイクから音声が届いていません（デバイスの接続とプライバシー設定を確認してください）。";
  else if (level.rms_dbfs < -60) {
    quietSince = quietSince || now;
    if (now - quietSince > 3000) message = "数秒間ほぼ無音です。ミュートや入力デバイスの選び間違いがないか確認してください。";
  } else quietSince = null;
  if (level.peak_dbfs > -1) message = "入力が大きすぎて音割れしています。マイクの音量を下げてください。";
  // hold a warning for 3 s: loud speech toggled it every poll (the layout flickered)
  if (message) { warnMessage = message; warnUntil = now + 3000; }
  const shown = now < warnUntil ? warnMessage : "";
  warn.textContent = shown;
  warn.classList.toggle("warn-on", !!shown);
}
let warnMessage = "", warnUntil = 0;
let liveTimer = null;
async function pollLive() {
  clearTimeout(liveTimer);
  if (closed) return;
  let live;
  const generation = turnGeneration;
  liveAbort = new AbortController();
  try {
    live = await api(`/api/live?since=${liveNext}&turn_since=${liveTurnStable}`, {signal: liveAbort.signal});
  } catch (e) {
    if (closed) return;
    liveTimer = setTimeout(pollLive, 1000);
    return;
  }
  if (generation !== turnGeneration) { liveTimer = setTimeout(pollLive, 0); return; }
  if (live.relabel_rev !== undefined && liveRev !== null && live.relabel_rev !== liveRev && (liveNext || liveTurnStable)) {
    liveRev = live.relabel_rev; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    liveTimer = setTimeout(pollLive, 0); return;
  }
  if (live.relabel_rev !== undefined) liveRev = live.relabel_rev;
  liveSnap = {state: live.state || "idle", paused: !!live.paused};
  renderLevel(live.level);
  renderChannelLevels(live.channel_levels, live.input_status);
  if (live.state !== "idle") renderLive(live);
  applyControls();
  const active = live.state === "running" || live.state === "stopping" || live.mictest;
  liveTimer = setTimeout(pollLive, active ? 100 : 1000); // incremental: cheap to ask often
}
// The text still being heard: every provisional line the server keeps (one
// per utterance, docs/REALTIME_FEEDBACK.md) is shown as soon as a poll brings
// it — typing it out at reading speed made the screen feel slow — and each
// final takes its line's place.
let livePartials = [];
const livePace = {stable: null};
function setLivePartials(lines) { livePartials = partialLines(lines || []); }
function renderLiveTranscript(stable) {
  const open = stable === null ? (liveFinal ? null : liveTurnStable) : stable;
  fillTranscript($("live-transcript"), liveSegs, liveTurns, views.live, open !== null && open < liveTurns.length ? open : null,
    liveFinal ? [] : livePartials);
}
function renderLive(live) {
  const activeLive = live.state === "running" || live.state === "stopping";
  if (liveCleared && !activeLive) return;
  const sentFrom = liveTurnStable;
  const changed = live.segments.length > 0 || (live.turns || []).length > 0 && JSON.stringify(liveTurns.slice(sentFrom)) !== JSON.stringify(live.turns);
  liveSegs.push(...live.segments);
  if (live.turns) liveTurns.splice(sentFrom, liveTurns.length - sentFrom, ...live.turns);
  liveTurnStable = live.turns_stable ?? liveTurns.length;
  const before = JSON.stringify(livePartials);
  setLivePartials(activeLive ? (live.partials || (live.partial ? [live.partial] : [])) : []);
  livePace.stable = activeLive ? liveTurnStable : null;
  if (changed || JSON.stringify(livePartials) !== before) renderLiveTranscript(livePace.stable);
  liveNext = live.next;
  const st = live.status || {};
  const labels = {running: live.paused ? "一時停止中" : "文字起こし中", stopping: "停止中（残りを処理しています）…", done: "停止しました", failed: "失敗: " + (live.error || "")};
  $("live-status").textContent = (labels[live.state] || live.state) + (live.device ? "・" + live.device : "");
  const lag = live.lag_seconds ?? 0;
  const speakers = live.speakers ?? identificationCounts(liveSegs).speakers;
  const identified = live.identified_segments ?? identificationCounts(liveSegs).identified_segments;
  $("live-cards").replaceChildren(
    card("経過", clock(live.elapsed_seconds)),
    card("遅れ（最大）", `${fmtSec(lag)}（${fmtSec(live.max_lag_seconds)}）`, lag > 30 ? "warn" : ""),
    card("話者", (speakers || 0) + " 人"),
    card("声紋で確定", (identified || 0) + " 区間"),
    ...latencyCards(live.latency));
  if ((live.state === "done" || live.state === "failed") && !liveFinal) {
    liveFinal = true;
    setTimeout(loadSessions, 500); // the run was saved (履歴)
    renderLiveTranscript(null);
    refresh().then(() => {
      const runs = (state && state.runs) || [];
      const run = runs.filter((r) => r.kind === "live").pop();
      if (run && run.verdict) {
        const ok = run.verdict.ok;
        $("live-verdict").replaceChildren(el("div", {class: "notice " + (ok ? "ok" : "warn")},
          ok ? `この PC は実時間に追いつきました（処理 RTF ${run.compute_rtf ?? "–"}、最大の遅れ ${fmtSec(run.max_lag_seconds)}）。`
             : "この PC では実時間に追いついていません: " + run.verdict.reasons.join("、")));
      }
    });
    const files = live.recording || {};
    $("live-recording").replaceChildren(...Object.keys(files).map((name) =>
      el("a", {class: "button", href: "/api/recording/" + encodeURIComponent(name), download: name}, name + " を保存")));
    if (Object.keys(files).length) $("live-recording").append(el("span", {class: "muted"}, "（アプリを終了すると消えます）"));
  }
}

$("report-text").addEventListener("change", (e) => { $("report-link").href = "/api/report" + (e.target.checked ? "?text=1" : ""); });

loadSystem(false);
// ---- 「この声は誰？」（話者を聞いて決める、diarization_deferred） ----
// The engine shows a person only from the user's answers (and voiceprints);
// it asks about a new voice or the least sure "?" piece. One question at a
// time, under the transcript's heading; "あとで" skips that piece here.
const askSkip = new Set();
let askShown = "", askTimer = 0;
function askTarget() {
  const s = state || {};
  if (s.file && s.file.state === "running") return "file";
  if (liveSnap && liveSnap.state === "running") return "live";
  return (document.querySelector("section.tab.active") || {}).id === "tab-live" ? "live" : "file";
}
async function pollAsk() {
  clearTimeout(askTimer);
  if (closed) return;
  let res = null;
  try { res = await api("/api/speaker/requests"); } catch (e) { /* engine busy: next time */ }
  const target = askTarget();
  const reqs = ((res && res.requests) || []).filter((r) => !askSkip.has(spanKey(r.t0, r.t1)));
  for (const t of ["file", "live"]) {
    const card = $(t + "-ask");
    if (card && (t !== target || !reqs.length)) { card.classList.add("hidden"); if (t === target) askShown = ""; }
  }
  if (reqs.length) showAsk(target, reqs[0]);
  askTimer = setTimeout(pollAsk, res && res.on ? 3000 : 10000);
}
function showAsk(target, r) {
  const card = $(target + "-ask");
  if (!card) return;
  const key = spanKey(r.t0, r.t1);
  if (askShown === key && !card.classList.contains("hidden")) return; // keep the name being typed
  askShown = key;
  const why = r.why === "new_voice" ? "新しい声です。" : "誰の声か迷っています。";
  const name = el("input", {class: "ask-name", placeholder: "新しい人の名前", autocomplete: "off", "aria-label": "新しい人の名前"});
  const answer = async (into, nm) => {
    card.querySelectorAll("button, input").forEach((b) => { b.disabled = true; });
    try {
      const res = await post("/api/speaker/answer", {t0: r.t0, t1: r.t1, into: into || "", name: nm || ""});
      askSkip.add(key);
      card.classList.add("hidden");
      askShown = "";
      // the same path as 話者を直す: the file result and the live lines take the new speakers
      afterFeedback(res, nm ? `「${nm}」の声として覚えました。` : "答えた人の声として覚えました。");
    } catch (error) { showError(error); card.querySelectorAll("button, input").forEach((b) => { b.disabled = false; }); }
    pollAsk();
  };
  const button = (cls, text, title, fn) => {
    const b = el("button", {type: "button", class: cls, title}, text);
    b.addEventListener("click", fn);
    return b;
  };
  const people = (r.candidates || []).map((c) =>
    button("ask-person", c.label || c.id, `この人です（近さ ${Number(c.score).toFixed(2)}）`, () => answer(c.id, "")));
  const add = button("primary", "この名前で", "新しい人として名前を付けます", () => {
    if (!name.value.trim()) { name.focus(); return; }
    answer("", name.value.trim());
  });
  name.addEventListener("keydown", (e) => { if (e.key === "Enter") add.click(); });
  const later = button("ask-later", "あとで", "この区間は今は答えません", () => {
    askSkip.add(key); card.classList.add("hidden"); askShown = ""; pollAsk();
  });
  const play = playButton(r.t0, r.t1, "");
  play.addEventListener("click", (e) => { e.stopPropagation(); playClip({id: target + "-transcript"}, play); });
  card.replaceChildren(
    el("span", {class: "ask-q"}, "この声は誰？"), play,
    el("span", {class: "muted ask-why"}, `${clock(r.t0)} – ${clock(r.t1)}　${why}`),
    ...people, name, add, later);
  card.classList.remove("hidden");
}
pollAsk();

/* While a file runs, ask ~7x a second: the state of a local app, and the
 * transcript comes as changes only (fileRows), so a long meeting costs no
 * more per poll than a short one. Idle: once a second. */
function refreshLoop() {
  if (closed) return;
  const running = state && state.file && state.file.state === "running";
  refresh().finally(() => { if (!closed) refreshTimer = setTimeout(refreshLoop, running ? 150 : 1000); /* the transcript comes as changes (fileRows) */ });
}
refreshLoop();
pollLive();
bindTranscriptClicks("file-transcript");
bindTranscriptClicks("live-transcript");

// ---- 保存した文字起こし（次回の起動でも、編集と音声ごと開ける） ----
function sessionWhen(sec) {
  const d = new Date((sec || 0) * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}/${p(d.getMonth() + 1)}/${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
async function loadSessions() {
  const box = $("session-list");
  if (!box) return;
  let r;
  try { r = await api("/api/sessions"); } catch (e) { return; }
  if (!r.available) {
    box.replaceChildren(el("p", {class: "muted"}, "文字起こしの保存は無効です（--no-user-settings / --no-save-transcripts）。"));
    return;
  }
  const shown = (r.shown || {}).file;
  if (!(r.sessions || []).length) {
    box.replaceChildren(el("p", {class: "muted"}, "まだありません。ファイルやリアルタイムの文字起こしが終わると、ここに保存されます。"));
    return;
  }
  box.replaceChildren(...r.sessions.map((x) => {
    const open = el("button", {type: "button", class: x.id === shown ? "" : "primary"}, x.id === shown ? "表示中" : "開く");
    open.disabled = x.id === shown;
    open.addEventListener("click", async () => {
      try {
        await post("/api/session/open", {id: x.id});
        fileResult = null; $("file-result").dataset.shown = "";
        showTab("file");
        await refresh();
        loadSessions();
      } catch (error) { showError(error); }
    });
    const del = el("button", {type: "button", title: "文字起こしと音声をこの PC から消します"}, "削除");
    del.addEventListener("click", async () => {
      if (!window.confirm(`「${x.name}」の文字起こしと音声を削除します。元に戻せません。`)) return;
      try { await post("/api/session/delete", {id: x.id}); loadSessions(); } catch (error) { showError(error); }
    });
    const len = x.audio_seconds ? `・${clock(x.audio_seconds)}` : "";
    return el("div", {class: "session-row"},
      el("div", {}, el("b", {}, x.name), " ",
        el("span", {class: "muted"}, `${x.kind === "live" ? "リアルタイム" : "ファイル"}・${sessionWhen(x.created)}${len}・${x.lines} 区間`
          + (x.edited ? "・編集あり" : "") + (x.audio ? "" : "・音声なし"))),
      x.preview ? el("div", {class: "muted session-preview"}, x.preview + "…") : null,
      el("div", {class: "row"}, open, del));
  }));
}
loadSessions();

// ---- 文字起こしの幅（左右の仕切りをドラッグ。タブごとに覚え、ダブルクリックで元に戻す） ----
document.querySelectorAll(".tab.fit .columns").forEach((cols) => {
  const left = cols.querySelector(".pane-left");
  if (!left) return;
  const tab = cols.closest(".tab").id;
  const key = "split:" + tab;
  const bar = el("div", {class: "splitter", role: "separator", "aria-orientation": "vertical", tabindex: "0",
    title: "ドラッグで文字起こしの幅を変えます（ダブルクリックで元に戻す・←→ キーでも動きます）"});
  left.after(bar);
  const minLeft = 320, minRight = 260;
  const apply = (px) => {
    const total = cols.getBoundingClientRect().width;
    const w = Math.max(minLeft, Math.min(total - minRight - 14, px));
    cols.style.setProperty("--left-w", Math.round(w) + "px");
    bar.setAttribute("aria-valuenow", String(Math.round(w)));
    return w;
  };
  const save = () => { try { localStorage.setItem(key, cols.style.getPropertyValue("--left-w")); } catch (e) { /* ignore */ } };
  try {
    const v = localStorage.getItem(key);
    if (v) cols.style.setProperty("--left-w", v);
  } catch (e) { /* storage blocked: default */ }
  bar.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    bar.setPointerCapture(event.pointerId);
    bar.classList.add("dragging");
    document.body.classList.add("col-resizing");
    const x0 = cols.getBoundingClientRect().left;
    const move = (e) => apply(e.clientX - x0);
    const up = () => {
      bar.removeEventListener("pointermove", move);
      bar.removeEventListener("pointerup", up);
      bar.removeEventListener("pointercancel", up);
      bar.classList.remove("dragging");
      document.body.classList.remove("col-resizing");
      save();
    };
    bar.addEventListener("pointermove", move);
    bar.addEventListener("pointerup", up);
    bar.addEventListener("pointercancel", up);
  });
  bar.addEventListener("dblclick", () => {
    cols.style.removeProperty("--left-w");
    try { localStorage.removeItem(key); } catch (e) { /* ignore */ }
  });
  bar.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const now = left.getBoundingClientRect().width;
    apply(now + (event.key === "ArrowRight" ? 40 : -40));
    save();
  });
});
