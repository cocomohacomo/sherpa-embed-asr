"""ベンチマークアプリの画面（1 枚の HTML。実行機はオフラインなので外部の読み込みは無い）。"""

from __future__ import annotations

PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sherpa-embed-asr ベンチマーク</title>
<style>
:root {
  --bg: #f6f7f9; --panel: #ffffff; --text: #1d2330; --muted: #5f6b7d; --line: #dde2ea;
  --accent: #2357d9; --accent-text: #ffffff; --ok: #1a7f45; --warn: #a15c00; --bad: #c2322b;
  --ok-bg: #e5f5ec; --warn-bg: #fff3df; --bad-bg: #fdeaea; --meter: #e9edf3;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14171c; --panel: #1d2128; --text: #e7eaf0; --muted: #9aa5b5; --line: #2e3440;
    --accent: #6b93ff; --accent-text: #0d1220; --ok: #5fd08e; --warn: #f0b45a; --bad: #ff7b72;
    --ok-bg: #173325; --warn-bg: #3a2c12; --bad-bg: #3d1c1b; --meter: #2a303a;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.6 "Segoe UI", "Yu Gothic UI", "Meiryo", system-ui, sans-serif; }
header { position: sticky; top: 0; z-index: 2; background: var(--panel); border-bottom: 1px solid var(--line);
  padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; }
header h1 { font-size: 16px; margin: 0 8px 0 0; }
header .modes { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; flex: 1 1 28em; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 13px; background: var(--meter);
  max-width: min(100%, 48em); white-space: normal; line-height: 1.4; }
main { max-width: 1280px; margin: 0 auto; padding: 16px; }
.columns { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(280px, 0.9fr); gap: 14px; align-items: start; }
.pane-left, .pane-right { min-width: 0; }
@media (max-width: 900px) { .columns { grid-template-columns: 1fr; } }
nav { display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: 12px; }
nav button { background: transparent; color: var(--muted); border: 1px solid transparent; }
nav button.active { background: var(--panel); color: var(--text); border-color: var(--line); }
section.tab { display: none; }
section.tab.active { display: block; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; margin-bottom: 14px; }
.panel h2 { font-size: 15px; margin: 0 0 10px; }
.row { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
button, select, a.button { font: inherit; text-decoration: none; display: inline-block; padding: 6px 12px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--panel); color: var(--text); cursor: pointer; }
button.primary { background: var(--accent); color: var(--accent-text); border-color: var(--accent); }
button:disabled { opacity: .45; cursor: not-allowed; }
.badge.ok { background: var(--ok-bg); color: var(--ok); }
.badge.warn { background: var(--warn-bg); color: var(--warn); }
.badge.bad { background: var(--bad-bg); color: var(--bad); }
.muted { color: var(--muted); }
.spacer { flex: 1; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; width: 220px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin-bottom: 10px; }
.card { border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }
.card .label { color: var(--muted); font-size: 12px; }
.card .value { font-size: 18px; font-variant-numeric: tabular-nums; }
.drop { border: 2px dashed var(--line); border-radius: 8px; padding: 22px; text-align: center; color: var(--muted); }
.drop.over { border-color: var(--accent); color: var(--text); }
.transcript { max-height: 420px; overflow-y: auto; border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; }
.status { display: inline-block; min-width: 4.5em; text-align: center; padding: 1px 8px; border-radius: 999px; font-size: 12px; white-space: nowrap; }
.status.ok { background: var(--ok-bg); color: var(--ok); }
.status.warn { background: var(--warn-bg); color: var(--warn); }
.status.fail { background: var(--bad-bg); color: var(--bad); }
.status.unknown, .status.skip { background: var(--meter); color: var(--muted); }
#requirements-table th { width: auto; white-space: nowrap; }
#requirements-table td:nth-child(-n+3) { white-space: nowrap; }
#requirements-table td.advice { color: var(--muted); font-size: 13px; }
.seg { padding: 3px 0; border-bottom: 1px dashed var(--line); }
.seg:last-child { border-bottom: 0; }
.seg .time { color: var(--muted); font-variant-numeric: tabular-nums; font-size: 12px; margin-right: 6px; }
.seg .spk { font-weight: 600; margin-right: 6px; }
.seg.picked { background: var(--ok-bg); cursor: pointer; }
.seg { cursor: pointer; }
.spk.identified { color: var(--ok); }
.spk.pending { color: var(--warn); }
.spk.unknown { color: var(--muted); }
.seg.open { border-left: 3px solid var(--accent); padding-left: 6px; }
.seg .parts { color: var(--muted); font-size: 12px; margin-left: 6px; }
.view { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.view button { border: 0; border-radius: 0; padding: 4px 10px; }
.view button.on { background: var(--accent); color: var(--accent-text); }
.turn-settings { margin-top: 8px; }
.turn-settings summary { cursor: pointer; color: var(--muted); }
.turn-settings .row { margin-top: 8px; }
.turn-settings input[type=number] { font: inherit; width: 84px; padding: 4px 6px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); color: var(--text); }
#vp-name { font: inherit; min-width: 12em; padding: 4px 6px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); color: var(--text); }
.meter { position: relative; height: 18px; background: var(--meter); border-radius: 4px; overflow: hidden; min-width: 220px; flex: 1; }
.meter .rms { position: absolute; inset: 0 auto 0 0; background: var(--ok); width: 0; }
.meter .peak { position: absolute; top: 0; bottom: 0; width: 3px; background: var(--text); left: 0; }
.meter.hot .rms { background: var(--bad); }
.notice { border-radius: 6px; padding: 8px 10px; margin: 8px 0; }
.notice.warn { background: var(--warn-bg); color: var(--warn); }
.notice.bad { background: var(--bad-bg); color: var(--bad); }
.notice.ok { background: var(--ok-bg); color: var(--ok); }
.events { max-height: 220px; overflow-y: auto; font-size: 13px; }
.hidden { display: none !important; }
code { font-size: 12px; word-break: break-all; }
@media (max-width: 640px) { th { width: 40%; } header h1 { width: 100%; } }
</style>
</head>
<body>
<header>
  <h1>sherpa-embed-asr ベンチマーク</h1>
  <span id="engine-badge" class="badge">起動中…</span>
  <div class="modes">
    <label class="row muted">ASR 実行
      <select id="engine-device"><option value="CPU">CPU（既定）</option></select>
    </label>
    <button id="engine-reload">読み直し</button>
    <label class="row muted" title="切り替えるとモデルを読み直します（処理中は切り替えられません）">
      <input id="engine-diar" type="checkbox"> 話者分離</label>
    <label class="row muted" title="Phase 20: 会議向け DER 閾値（change 0.40 / absorb 0.08）。読み直します。">
      <input id="engine-der" type="checkbox"> 会議向け閾値</label>
    <label class="row muted" title="声紋を事前登録するか、文字起こし中の発話に名前を付けると次回から氏名で出ます。">
      <input id="engine-vp" type="checkbox"> 声紋識別</label>
  </div>
  <span class="spacer"></span>
  <button id="quit">終了</button>
</header>
<main>
  <div id="fatal" class="notice bad hidden"></div>
  <nav>
    <button data-tab="system" class="active">環境</button>
    <button data-tab="file">ファイル</button>
    <button data-tab="live">リアルタイム</button>
    <button data-tab="report">レポート</button>
  </nav>
  <div id="vp-holder" class="hidden"><div id="voiceprint-panel" class="panel hidden"></div></div>

  <section id="tab-system" class="tab active">
    <div class="panel">
      <div class="row"><h2>動作条件</h2><span class="spacer"></span><button id="system-refresh">再取得</button></div>
      <div id="requirements-summary"></div>
      <div class="table-wrap"><table id="requirements-table"></table></div>
      <p class="muted">「必須」を満たさないと動きません。「推奨」を満たさなくても動きますが、実時間に追いつかないことがあります。本製品の ASR は <strong>CPU 既定</strong>（Zipformer + VAD）です。速さはファイルとリアルタイムで測ってください。</p>
    </div>
    <div class="panel">
      <h2>この PC</h2>
      <div id="bundle-missing"></div>
      <div class="table-wrap"><table id="system-table"></table></div>
    </div>
    <div class="panel">
      <h2>いまのエンジン</h2>
      <p class="muted">ヘッダーのチェックで切り替わります（処理中は切り替えられません）。ブラウザ版は話者分離と声紋が既定 ON です。声紋は C++ native（無いときだけ Python / oed）です。ファイルとリアルタイムの処理中に発話をクリックして名前を付けられます。確定後は保留にするか、別の人として付け直せます。</p>
      <div class="table-wrap"><table id="engine-now-table"></table></div>
    </div>
    <div class="panel">
      <h2>エンジンの読み込み</h2>
      <p class="muted">Zipformer モデルの読み込み時間です（CPU 既定。OpenVINO EP は <code>SHERPA_ONNX_OPENVINO=1</code> の opt-in 時のみ）。</p>
      <div class="table-wrap"><table id="loads-table"></table></div>
    </div>
    <div class="panel">
      <h2>用語辞書</h2>
      <p class="muted">固有名詞・専門用語を下の欄に書くか、ファイル（JSON / CSV / TSV）を読み込んで編集し、「適用」します。
        用語を認識時に優先し（ホットワード）、読みがかなで出たとき・別名・カタカナの書き間違いを用語に直します。適用するとエンジンを読み直します。</p>
      <details class="muted"><summary>書き方</summary>
        <div>CSV（1 行に 1 語）: <code>用語,読み,別名1|別名2,重み</code>。読み・別名・重みは省略できます。1 行目に <code>用語,読み,別名,重み</code> の見出しを付けても構いません。<code>#</code> で始まる行は無視します。</div>
        <pre>占星学,せんせいがく
日向,ひなた
クバネティス,くばねてぃす,クーバネティス|kube
新決議案,しんけつぎあん,,5</pre>
        <div>JSON: <code>[{"term": "クバネティス", "reading": "くばねてぃす", "aliases": ["クーバネティス"], "boost": 4}]</code>（用語だけの <code>["占星学", "大洋"]</code> も可）</div>
        <div>読み（ひらがな）を付けると、認識結果がかなで出たときに用語へ直します（3 文字以上）。重みはホットワードの強さを用語ごとに上書きします（既定は用語の長さで自動）。</div>
      </details>
      <textarea id="dict-text" rows="8" spellcheck="false" style="width:100%;box-sizing:border-box;font-family:monospace;margin-top:6px" placeholder="占星学,せんせいがく&#10;日向,ひなた&#10;クバネティス,くばねてぃす,クーバネティス|kube"></textarea>
      <div class="row" style="margin-top:6px">
        <input id="dict-file" type="file" accept=".json,.csv,.tsv,.txt,application/json,text/csv,text/plain">
        <label class="row">形式 <select id="dict-format"><option value="auto">自動判別</option><option value="csv">CSV</option><option value="tsv">TSV</option><option value="json">JSON</option></select></label>
        <label class="row">ホットワードの強さ <input id="dict-score" type="number" min="0" max="10" step="0.5" placeholder="既定" style="width:5em"></label>
        <button id="dict-apply" class="primary">適用</button>
        <button id="dict-clear">解除</button>
      </div>
      <div id="dict-status" class="muted" style="margin-top:6px">読み込み中…</div>
    </div>
  </section>

  <section id="tab-file" class="tab">
    <div class="columns">
      <div class="pane-left">
        <div class="panel">
          <h2>処理状況</h2>
          <div id="file-status" class="muted">右の設定からファイルを選ぶと、進行状況がここに出ます。</div>
        </div>
        <div id="file-result" class="panel hidden">
          <h2>結果</h2>
          <div id="file-cards" class="cards"></div>
          <div id="file-warnings"></div>
          <details><summary>工程ごとの時間</summary><div class="table-wrap"><table id="file-stages"></table></div></details>
          <div class="row" style="margin-top:10px"><span class="muted">表示</span>
            <span class="view" data-target="file"><button data-mode="turns" class="on">発話（話者ごとにまとめる）</button><button data-mode="segments">区間</button></span>
            <span class="muted turn-summary"></span></div>
          <div class="turn-settings-slot"></div>
          <div id="file-transcript" class="transcript" style="margin-top:8px"></div>
        </div>
      </div>
      <div class="pane-right">
        <div class="panel">
          <h2>設定</h2>
          <div id="drop" class="drop">ここに音声ファイル（WAV / FLAC / OGG / MP3 / AIFF など・任意サンプリングレート）をドロップ、または
            <input id="file-input" type="file" accept=".wav,.flac,.ogg,.oga,.opus,.mp3,.m4a,.mp4,.aac,.aiff,.aif,.caf,.w64,audio/*"></div>
          <div class="row" style="margin-top:10px">
            <button id="file-start" class="primary" disabled>文字起こし</button>
            <button id="file-pause" disabled title="続きは「再開」で">一時停止</button>
            <button id="file-stop" disabled title="ここまでの結果を残して終える">停止</button>
            <button id="file-cancel" disabled title="結果を残さずに取り消す">キャンセル</button>
          </div>
          <div class="row" id="file-relabel-row" style="margin-top:10px">
            <span class="muted">話者</span><span id="file-speakers">-</span>
            <label class="muted">話者数を指定して振り直す
              <input id="file-num-speakers" type="number" min="0" max="64" value="2" style="width:4.5em"></label>
            <button id="file-relabel" title="声の特徴でこの人数にまとめ直す（0 = 自動）">振り直す</button>
            <span id="file-relabel-status" class="muted"></span>
          </div>
          <div class="row" style="margin-top:10px">
            <button id="file-clear" type="button">文字起こし結果を削除</button>
          </div>
        </div>
        <div id="file-vp-slot"></div>
      </div>
    </div>
  </section>

  <section id="tab-live" class="tab">
    <div class="columns">
      <div class="pane-left">
        <div class="panel">
          <h2>処理状況</h2>
          <div id="live-status" class="muted">右の設定から開始すると、進行状況がここに出ます。</div>
          <div class="row" style="margin-top:10px">
            <div class="meter" id="meter"><div class="rms"></div><div class="peak"></div></div>
            <span id="meter-text" class="muted" style="min-width:150px">-- dBFS</span>
          </div>
          <div id="meter-warning" class="notice warn hidden"></div>
          <div id="live-cards" class="cards" style="margin-top:10px"></div>
          <div id="live-verdict"></div>
          <div id="live-recording" class="row"></div>
        </div>
        <div class="panel">
          <h2>文字起こし</h2>
          <div class="row"><span class="muted">表示</span>
            <span class="view" data-target="live"><button data-mode="turns" class="on">発話（話者ごとにまとめる）</button><button data-mode="segments">区間</button></span>
            <span class="muted"><span class="turn-summary"></span>枠線付きはまだ伸びる発話。</span></div>
          <div class="turn-settings-slot"></div>
          <div id="live-transcript" class="transcript" style="margin-top:8px"><span class="muted">開始すると、確定した文がここに出ます（1 窓 30 秒ごと）。声紋 ON なら処理中に発話をクリックして名前を付けられます。確定後は保留にするか、別の人として付け直せます。</span></div>
        </div>
      </div>
      <div class="pane-right">
        <div class="panel">
          <h2>設定</h2>
          <div class="row">
            <select id="mic-device"><option value="">既定のマイク</option></select>
            <button id="mictest">マイクテスト</button>
          </div>
          <div id="mic-unavailable" class="notice warn hidden"></div>
          <label class="row" style="margin-top:10px"><input id="live-record" type="checkbox"> 原本の WAV とジャーナルを残す</label>
          <div class="row" style="margin-top:10px">
            <button id="live-start" class="primary">開始</button>
            <button id="live-pause" disabled>一時停止</button>
            <button id="live-stop" disabled>停止</button>
          </div>
          <div class="row" style="margin-top:10px">
            <button id="live-clear" type="button">文字起こし結果を削除</button>
          </div>
        </div>
        <div id="live-vp-slot"></div>
      </div>
    </div>
  </section>

  <section id="tab-report" class="tab">
    <div class="panel">
      <h2>実行の記録</h2>
      <div class="table-wrap"><table id="runs-table"></table></div>
      <div class="row" style="margin-top:10px">
        <label class="row"><input id="report-text" type="checkbox"> 文字起こしの本文も含める</label>
        <a id="report-link" class="button" href="/api/report" download>レポートを JSON で保存</a>
      </div>
      <p class="muted">既定では本文を含めません（調査で会話の内容を持ち出さないため）。環境・読み込み時間・RTF・工程ごとの時間・警告が入ります。</p>
    </div>
  </section>

  <div class="panel">
    <h2>警告とできごと</h2>
    <div id="events" class="events muted">まだありません。</div>
  </div>
</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const HEADERS = {"X-WDS-Request": "1"};
const MAX_UPLOAD = 1024 * 1024 * 1024;
let state = null, system = null, liveNext = 0, liveShown = false, liveFinal = null;
// 表示（発話 / 区間）と、受け取った区間・発話。発話は最後の 1 つだけが伸びる。
const views = {file: "turns", live: "turns"};
let fileResult = null, liveSegs = [], liveTurns = [], liveTurnStable = 0, liveRev = null;
// 発話のまとめ方（サーバの設定。変えると、ファイルとリアルタイムの発話を作り直す）。
let turnOptions = null, turnDefaults = null, turnGeneration = 0;
let quietSince = null, levelSince = null, selectedFile = null, closed = false;
let refreshTimer = null, liveAbort = null, refreshAbort = null;
let lastDictReady = null;
let selectedSeg = null;
let enrollBusy = false;
let pendingSegs = [];
let fileCleared = false;
let liveCleared = false;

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
function showError(error) { alert(error.message || String(error)); }

// --- タブ ---
document.querySelectorAll("nav button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b === button));
    document.querySelectorAll("section.tab").forEach((s) => s.classList.toggle("active", s.id === "tab-" + button.dataset.tab));
    placeVoiceprint(button.dataset.tab);
  });
});
function placeVoiceprint(tab) {
  const box = $("voiceprint-panel");
  const holder = $("vp-holder");
  const slot = (tab === "file") ? $("file-vp-slot") : (tab === "live") ? $("live-vp-slot") : holder;
  if (box && slot && box.parentElement !== slot) slot.appendChild(box);
}

// --- 環境 ---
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
  out.push(["会議向け閾値", "画面の「会議向け閾値」で ON（change 0.40 / absorb 0.08。--der-profile でも可）"]);
  const adapters = info.display_adapters;
  if (Array.isArray(adapters)) {
    adapters.forEach((a, i) => out.push([`ディスプレイ ${i + 1}`, `${a.name}（ドライバ ${a.driver_version || "–"}、${a.driver_date || "–"}）`]));
  } else if (adapters && adapters.error) out.push(["ディスプレイ", errorOf(adapters)]);
  // OpenVINO: あるならデバイスを出す。動作条件の必須にはしない（CPU 既定）。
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
}
$("system-refresh").addEventListener("click", () => loadSystem(true));

// --- エンジン ---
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
    // CPU 既定なので「GPU を使えず CPU」は警告にしない（製品の正常経路）。
    const ovOptIn = !!(system && system.product && system.product.openvino_ep_opt_in);
    const fallback = ((state && state.events) || []).some((e) => e.code === "asr_device_fallback" || e.code === "ov_fallback");
    const fell = ovOptIn && engine.asr_device === "CPU" && (fallback || engine.requested_device === "GPU");
    const flags = engineFlagList(engine);
    const flagText = flags.length ? "・" + flags.join("・") : "";
    badge.className = "badge " + (fell ? "warn" : "ok");
    badge.textContent = `準備完了（ASR: ${engine.asr_device || "CPU"}${fell ? "・OpenVINO から CPU へフォールバック" : ""}${flagText}、読み込み ${fmtSec(engine.load_seconds)}）`;
  } else { badge.className = "badge"; badge.textContent = "準備中…"; }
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
function stopPolling() {
  closed = true;
  if (refreshTimer) { clearInterval(refreshTimer); refreshTimer = null; }
  clearTimeout(liveTimer);
  if (liveAbort) { try { liveAbort.abort(); } catch (e) { /* 無視 */ } }
  if (refreshAbort) { try { refreshAbort.abort(); } catch (e) { /* 無視 */ } }
}
$("quit").addEventListener("click", async () => {
  if (!confirm("アプリを終了しますか？（マイクを止め、モデルを解放します）")) return;
  stopPolling();
  $("quit").disabled = true;
  document.body.replaceChildren(el("main", {}, el("div", {class: "panel"}, "終了しています…")));
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 4000);
  try {
    await fetch("/api/shutdown", {
      method: "POST",
      headers: {...HEADERS, "Content-Type": "application/json", "Connection": "close"},
      body: "{}",
      signal: ctrl.signal,
    });
  } catch (e) { /* サーバが先に止まった */ }
  clearTimeout(timer);
  document.body.replaceChildren(el("main", {}, el("div", {class: "panel"}, "終了しました。このタブは閉じてかまいません。")));
});

// --- 用語辞書 ---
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
  /* Show the dictionary in use until the user starts editing. */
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

// --- 状態の一覧 ---
function renderEvents(events) {
  const box = $("events");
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
async function refresh() {
  if (closed) return;
  refreshAbort = new AbortController();
  try {
    state = await api("/api/state", {signal: refreshAbort.signal});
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
  updateButtons();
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

// --- ファイル ---
function pickFile(file) {
  selectedFile = file || null;
  $("file-status").textContent = selectedFile ? `${selectedFile.name}（${(selectedFile.size / 1024 / 1024).toFixed(1)} MB）` : "";
  updateButtons();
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
  const job = state && state.file;
  if (job && job.state === "running") {
    showError(new Error("処理中は結果を消せません。"));
    return;
  }
  const r = job && job.result;
  if (r) $("file-result").dataset.shown = r.started_at + r.name;
  fileCleared = true;
  fileResult = null;
  selectedSeg = null;
  $("file-result").classList.add("hidden");
  $("file-transcript").replaceChildren();
  $("file-cards").replaceChildren();
  $("file-warnings").replaceChildren();
  $("file-status").textContent = "結果を消しました。";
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
  $("file-relabel").disabled = false;
});
function showSpeakers(r) {
  $("file-speakers").textContent = r && r.speakers != null ? `${r.speakers} 人` + (r.num_speakers ? `（${r.num_speakers} 人指定）` : "（自動）") : "-";
}
function fileControls(job) {
  const running = !!job && job.state === "running" && job.controllable && !job.stopping;
  $("file-pause").disabled = !running;
  $("file-stop").disabled = !running;
  $("file-cancel").disabled = !running;
  const paused = running && job.paused;
  $("file-pause").dataset.paused = paused ? "1" : "0";
  $("file-pause").textContent = paused ? "再開" : "一時停止";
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
function speakerBadge(s) {
  const [t0, t1] = speechSpan(s);
  const held = isPending(t0, t1);
  const status = held ? "pending" : (s.speaker_status || (s.speaker_enrolled ? "identified" : ""));
  const label = held ? (s.speaker_name || s.speaker || "保留") : (s.speaker_name || s.speaker || "話者なし");
  const cls = status === "identified" || s.speaker_enrolled ? "spk identified"
    : status === "pending" ? "spk pending"
    : (status ? "spk unknown" : "spk");
  const title = status ? `${status}${s.speaker_confidence != null ? " " + Number(s.speaker_confidence).toFixed(2) : ""}` : "";
  const node = el("span", {class: cls, title}, label);
  if (held || status === "pending") node.append(" ", el("span", {class: "status warn"}, "保留"));
  else if (status === "identified") node.append(" ", el("span", {class: "status ok"}, "確定"));
  else if (status === "unidentifiable") node.append(" ", el("span", {class: "status warn"}, "保留"));
  else if (status === "unknown") node.append(" ", el("span", {class: "status unknown"}, "不明"));
  return node;
}
function isPicked(t0, t1) {
  return selectedSeg && Math.abs(selectedSeg.t0 - t0) < 0.05 && Math.abs(selectedSeg.t1 - t1) < 0.05;
}
function segmentLine(s) {
  const [t0, t1] = speechSpan(s);
  return el("div", {class: "seg" + (isPicked(t0, t1) ? " picked" : ""), "data-t0": String(t0), "data-t1": String(t1), "data-speaker": s.speaker || ""},
    el("span", {class: "time"}, `${clock(s.start)} – ${clock(s.end)}`),
    speakerBadge(s),
    s.text, s.overlapped ? el("span", {class: "muted"}, "（重なり）") : null);
}
function turnLine(t, open) {
  const parts = (t.parts || []).length;
  const [t0, t1] = speechSpan(t);
  return el("div", {class: "seg" + (open ? " open" : "") + (isPicked(t0, t1) ? " picked" : ""), "data-t0": String(t0), "data-t1": String(t1), "data-speaker": t.speaker || ""},
    el("span", {class: "time"}, `${clock(t.start)} – ${clock(t.end)}`),
    speakerBadge(t),
    t.text, t.overlapped ? el("span", {class: "muted"}, "（重なり）") : null,
    parts > 1 ? el("span", {class: "parts"}, `${parts} 区間`) : null);
}
function fillTranscript(box, segments, turns, mode, openFrom) {
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  const lines = mode === "turns"
    ? turns.map((t, i) => turnLine(t, openFrom !== null && i >= openFrom))
    : segments.map(segmentLine);
  box.replaceChildren(...(lines.length ? lines : [el("span", {class: "muted"}, "文字は出ませんでした。")]));
  if (atBottom) box.scrollTop = box.scrollHeight;
}
function bindTranscriptClicks(id) {
  const box = $(id);
  if (!box || box.dataset.vpBound) return;
  box.dataset.vpBound = "1";
  box.addEventListener("click", (event) => {
    const row = event.target.closest(".seg");
    if (!row || row.dataset.t0 == null) return;
    selectedSeg = {t0: Number(row.dataset.t0), t1: Number(row.dataset.t1), speaker: row.dataset.speaker || ""};
    box.querySelectorAll(".seg").forEach((s) => s.classList.toggle("picked", s === row));
    const other = id === "file-transcript" ? $("live-transcript") : $("file-transcript");
    if (other) other.querySelectorAll(".seg.picked").forEach((s) => s.classList.remove("picked"));
    renderVoiceprint();
  });
}
function vpState() {
  return (state && state.engine && state.engine.voiceprint_state) || {};
}
function renderVoiceprint() {
  const box = $("voiceprint-panel");
  if (!box) return;
  const vp = vpState();
  const on = !!(state && state.engine && state.engine.voiceprint);
  box.classList.toggle("hidden", !on);
  if (!on) { box.replaceChildren(); return; }
  const keepIds = ["vp-name", "vp-enroll-file"];
  if (enrollBusy || (document.activeElement && keepIds.includes(document.activeElement.id))) {
    const status = $("vp-status");
    if (status && !enrollBusy) {
      status.textContent = vp.reason || (selectedSeg
        ? `選択 ${clock(selectedSeg.t0)}–${clock(selectedSeg.t1)} ${selectedSeg.speaker || ""}`
        : "ファイル / リアルタイムの発話をクリックして名前を付けるか、先に声紋を登録します");
    }
    return;
  }
  const keep = ($("vp-name") && $("vp-name").value) || "";
  const profiles = vp.profiles || [];
  const suggestions = vp.suggestions || [];
  const selected = selectedSeg
    ? `選択 ${clock(selectedSeg.t0)}–${clock(selectedSeg.t1)} ${selectedSeg.speaker || ""}`
    : "ファイル / リアルタイムの発話をクリックして名前を付けるか、先に声紋を登録します";
  const list = profiles.length
    ? profiles.map((p) => `${p.name || p.id}（${p.samples} 本 / ${p.seconds} 秒）`).join("、")
    : "まだ登録がありません（話者あたり合計 20 秒以上を推奨）";
  const chips = suggestions.map((sg) => {
    const b = el("button", {type: "button", title: sg.why || ""}, `${clock(sg.t0)} ${sg.speaker || "？"}`);
    b.addEventListener("click", () => {
      selectedSeg = {t0: sg.t0, t1: sg.t1, speaker: sg.speaker || ""};
      renderVoiceprint();
      const input = $("vp-name");
      if (input && sg.speaker && !String(sg.speaker).startsWith("spk_")) input.value = sg.speaker;
    });
    return b;
  });
  const name = el("input", {id: "vp-name", placeholder: "表示名（例: 田中）"});
  name.value = keep;
  const labeled = !!(selectedSeg && selectedSeg.speaker && !String(selectedSeg.speaker).startsWith("spk_") && !isPending(selectedSeg.t0, selectedSeg.t1));
  const labelBtn = el("button", {class: "primary", type: "button"}, "この人にする");
  const rejectBtn = el("button", {type: "button"}, "この人ではない");
  const holdBtn = el("button", {type: "button"}, "保留にする");
  const reassignBtn = el("button", {type: "button"}, "別の人にする");
  const saveBtn = el("button", {type: "button"}, "声紋を保存");
  const status = el("span", {id: "vp-status", class: "muted"}, selected);
  holdBtn.disabled = !labeled;
  reassignBtn.disabled = !labeled;
  labelBtn.addEventListener("click", () => voiceprintLabel());
  rejectBtn.addEventListener("click", () => voiceprintReject());
  holdBtn.addEventListener("click", () => voiceprintHold());
  reassignBtn.addEventListener("click", () => voiceprintReassign());
  saveBtn.addEventListener("click", () => voiceprintSave());
  const enrollFile = el("input", {id: "vp-enroll-file", type: "file", accept: "audio/*,.wav,.flac,.ogg,.mp3,.m4a,.webm"});
  const enrollFileBtn = el("button", {type: "button"}, "ファイルから事前登録");
  const enrollMicBtn = el("button", {type: "button"}, "マイクで 20 秒登録");
  enrollFileBtn.addEventListener("click", () => voiceprintEnrollFile());
  enrollMicBtn.addEventListener("click", () => voiceprintEnrollMic());
  const busy = state && state.busy;
  enrollMicBtn.disabled = busy === "live";
  const notice = (vp.available === false)
    ? el("p", {class: "notice warn"}, vp.reason || "声紋エンジンが使えていません。C++ ライブラリをビルドするか、隣接の onnx-embed-diarization を入れてください。")
    : el("p", {class: "muted"}, "会議の前に 20 秒ほど登録するか、処理中の発話をクリックして名前を付けます。確定した区間は「保留にする」で声紋から外すか、「別の人にする」で付け直せます。");
  const kids = [
    el("h2", {}, "声紋"),
    notice,
    el("div", {class: "muted"}, "登録: " + list),
    el("div", {class: "row", style: "margin-top:6px"}, name, labelBtn, rejectBtn, holdBtn, reassignBtn, saveBtn, status),
    el("div", {class: "row", style: "margin-top:6px"},
      el("span", {class: "muted"}, "事前登録"), enrollFile, enrollFileBtn, enrollMicBtn),
  ];
  if (chips.length) {
    kids.push(el("div", {class: "row", style: "margin-top:6px"}, el("span", {class: "muted"}, "確認するとよい発話"), ...chips));
  }
  box.replaceChildren(...kids);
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
  const name = ($("vp-name") && $("vp-name").value.trim()) || selectedSeg.speaker;
  if (!name || String(name).startsWith("spk_")) { showError(new Error("表示名を入れてください。")); return; }
  try {
    const r = await post("/api/voiceprint/label", {t0: selectedSeg.t0, t1: selectedSeg.t1, speaker_id: name, display_name: name});
    clearPending(selectedSeg.t0, selectedSeg.t1);
    selectedSeg.speaker = name;
    applyVoiceprintFile(r);
    liveRev = null;
    liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
    renderVoiceprint();
  } catch (error) { showError(error); }
}
async function voiceprintUnlabel() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  try {
    const r = await post("/api/voiceprint/unlabel", {t0: selectedSeg.t0, t1: selectedSeg.t1});
    applyVoiceprintFile(r);
    liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
    renderVoiceprint();
  } catch (error) { showError(error); }
}
async function voiceprintReject() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  const name = ($("vp-name") && $("vp-name").value.trim()) || selectedSeg.speaker;
  if (!name || String(name).startsWith("spk_")) { showError(new Error("対象の表示名を入れてください。")); return; }
  try {
    const r = await post("/api/voiceprint/reject", {t0: selectedSeg.t0, t1: selectedSeg.t1, speaker_id: name});
    applyVoiceprintFile(r);
    liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
    renderVoiceprint();
  } catch (error) { showError(error); }
}
async function voiceprintSave() {
  try {
    const r = await post("/api/voiceprint/save", {});
    if ($("vp-status")) $("vp-status").textContent = r.saved ? `保存しました（${r.saved}）` : "保存しました";
  } catch (error) { showError(error); }
}
async function voiceprintHold() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  try {
    const r = await post("/api/voiceprint/unlabel", {t0: selectedSeg.t0, t1: selectedSeg.t1});
    markPending(selectedSeg.t0, selectedSeg.t1);
    selectedSeg.speaker = "";
    applyVoiceprintFile(r);
    liveRev = null; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    await refresh();
    renderVoiceprint();
  } catch (error) { showError(error); }
}
async function voiceprintReassign() {
  if (!selectedSeg) { showError(new Error("先に発話をクリックしてください。")); return; }
  const name = ($("vp-name") && $("vp-name").value.trim()) || "";
  const cur = selectedSeg.speaker || "";
  if (!name || String(name).startsWith("spk_")) { showError(new Error("別の表示名を入れてください。")); return; }
  if (name === cur) { showError(new Error("今と違う表示名を入れてください。")); return; }
  try {
    await post("/api/voiceprint/unlabel", {t0: selectedSeg.t0, t1: selectedSeg.t1});
    await voiceprintLabel();
  } catch (error) { showError(error); }
}
function enrollName() {
  const name = ($("vp-name") && $("vp-name").value.trim()) || "";
  if (!name || String(name).startsWith("spk_")) {
    throw new Error("表示名を入れてください。");
  }
  return name;
}
async function postEnroll(blob, filename, name) {
  const body = new FormData();
  body.append("speaker_id", name);
  body.append("display_name", name);
  body.append("file", blob, filename);
  return api("/api/voiceprint/enroll", {method: "POST", headers: HEADERS, body});
}
async function voiceprintEnrollFile() {
  const input = $("vp-enroll-file");
  const file = input && input.files && input.files[0];
  try {
    const name = enrollName();
    if (!file) throw new Error("登録する音声ファイルを選んでください。");
    enrollBusy = true;
    if ($("vp-status")) $("vp-status").textContent = `事前登録しています（${name}）…`;
    const r = await postEnroll(file, file.name || "enroll.wav", name);
    if ($("vp-status")) $("vp-status").textContent =
      `事前登録しました（${name}${r.seconds != null ? "、" + r.seconds + " 秒" : ""}）`;
    await refresh();
  } catch (error) { showError(error); }
  finally { enrollBusy = false; renderVoiceprint(); }
}
async function voiceprintEnrollMic() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(new Error("このブラウザではマイク登録できません。WAV を選んでください。"));
    return;
  }
  let stream = null;
  try {
    const name = enrollName();
    enrollBusy = true;
    renderVoiceprint();
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
    const rec = new MediaRecorder(stream);
    const chunks = [];
    rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) chunks.push(ev.data); };
    const stopped = new Promise((resolve, reject) => {
      rec.onstop = () => resolve();
      rec.onerror = () => reject(new Error("録音に失敗しました。"));
    });
    rec.start();
    for (let left = 20; left > 0; left--) {
      if ($("vp-status")) $("vp-status").textContent = `マイク登録中… 残り ${left} 秒（${name}）`;
      await new Promise((done) => setTimeout(done, 1000));
    }
    rec.stop();
    await stopped;
    const blob = new Blob(chunks, {type: rec.mimeType || "audio/webm"});
    const r = await postEnroll(blob, "enroll.webm", name);
    if ($("vp-status")) $("vp-status").textContent =
      `事前登録しました（${name}${r.seconds != null ? "、" + r.seconds + " 秒" : ""}）`;
    await refresh();
  } catch (error) { showError(error); }
  finally {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    enrollBusy = false;
    renderVoiceprint();
  }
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
// --- 発話のまとめ方 ---
const TURN_FIELDS = [
  ["max_gap_seconds", "number", "同じ話者でも、この無音（秒）をはさんだら分ける", "0.5"],
  ["max_turn_seconds", "number", "発話の最大の長さ（秒、0 で区切らない）", "5"],
  ["merge_unknown", "flag", "話者なしの区間もまとめる"],
  ["absorb_backchannel", "flag", "他の話者の短い相槌をまたいで続ける"],
  ["backchannel_seconds", "number", "相槌とみなす長さ（秒）", "0.1"],
];
function turnSummary(o) {
  const rules = [`無音 ${o.max_gap_seconds} 秒`];
  if (o.max_turn_seconds > 0) rules.push(`長さ ${o.max_turn_seconds} 秒`);
  let text = `発話は、同じ話者が続く区間を 1 つにまとめたもの（${rules.join("・")}で区切る`;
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
  // ファイルの結果は次の状態の取得で描き直し、リアルタイムの発話は最初から受け取り直す
  // （問い合わせの途中で変えたときは、その応答を捨てる）。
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
function renderFilePreview(job) {
  /* Mid-run: committed finals + current partial (live-style open last turn). */
  $("file-result").classList.remove("hidden");
  const segs = job.segments || [];
  const turns = job.turns || [];
  const partial = job.partial_text || "";
  const box = $("file-transcript");
  if (views.file === "turns") {
    fillTranscript(box, segs, turns, "turns", turns.length ? turns.length - 1 : null);
  } else {
    fillTranscript(box, segs, turns, "segments", null);
  }
  if (partial) {
    box.appendChild(el("div", {class: "seg open"},
      el("span", {class: "time"}, "…"),
      el("span", {class: "spk"}, "途中"),
      partial));
    box.scrollTop = box.scrollHeight;
  }
  const n = segs.length;
  const pos = job.duration_seconds
    ? `・${fmtSec(job.position_seconds)} / ${fmtSec(job.duration_seconds)}（${Math.floor(100 * job.position_seconds / job.duration_seconds)}%）`
    : "";
  const what = job.stopping ? "を止めています" : job.paused ? "を一時停止中" : "を処理中";
  $("file-status").textContent =
    `${job.name} ${what}… ${fmtSec(job.elapsed_seconds)}` + pos +
    (n ? `（確定 ${n} 区間）` : "") +
    (partial ? "・途中テキストあり" : "");
}
function renderFile(st) {
  const job = st.file;
  fileControls(job);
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
      $("file-result").classList.add("hidden");
      fileResult = null;
    }
    return;
  }
  if (fileCleared) return;
  const r = job.result;
  if (!r || $("file-result").dataset.shown === r.started_at + r.name) return;
  $("file-result").dataset.shown = r.started_at + r.name;
  $("file-status").textContent = r.stopped
    ? `${job.name} を途中で停止しました（${fmtSec(r.audio_seconds)} / ${fmtSec(r.total_audio_seconds)} を処理）。`
    : `${job.name} の処理が終わりました。`;
  $("file-result").classList.remove("hidden");
  const fileCards = [
    card("音声の長さ", fmtSec(r.audio_seconds)), card("処理時間", fmtSec(r.processing_seconds)),
    card("RTF", r.rtf.toFixed(2)), card("ASR デバイス", r.asr_device),
    card("判定", r.rtf <= 1 ? "実時間より速い" : "実時間より遅い")];
  if (r.speakers != null) fileCards.push(card("話者", r.speakers + " 人"));
  if (r.identified_segments) fileCards.push(card("声紋で確定", r.identified_segments + " 区間"));
  $("file-cards").replaceChildren(...fileCards);
  warningsBox($("file-warnings"), r.warnings);
  stagesTable($("file-stages"), r.stages);
  fileResult = r;
  showSpeakers(r);
  $("file-relabel-status").textContent = "";
  fillTranscript($("file-transcript"), r.segments, r.turns || [], views.file, null);
}

// --- リアルタイム ---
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
    liveNext = 0; liveFinal = null; liveRev = null; liveCleared = false;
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
});
$("live-pause").addEventListener("click", async () => {
  const paused = $("live-pause").dataset.paused === "1";
  try { await post(paused ? "/api/live/resume" : "/api/live/pause"); } catch (error) { showError(error); }
});
$("live-stop").addEventListener("click", async () => {
  try { await post("/api/live/stop"); } catch (error) { showError(error); }
  refresh();
});
function updateButtons() {
  const ready = state && state.engine.ready;
  const busy = state ? state.busy : null;
  $("file-start").disabled = !(ready && selectedFile && !busy);
  $("file-clear").disabled = busy === "file";
  $("live-clear").disabled = busy === "live";
  const micOk = !system || (system.audio && system.audio.available);
  $("live-start").disabled = !(ready && micOk && (!busy || busy === "mictest"));
  $("mictest").disabled = !micOk || busy === "live" || busy === "file";
  $("mictest").textContent = busy === "mictest" ? "マイクテストを止める" : "マイクテスト";
  $("engine-reload").disabled = busy === "file" || busy === "live" || (state && state.engine.loading);
  const eng = state ? state.engine : null;
  const diar = $("engine-diar");
  diar.checked = !!(eng && eng.diarization);
  diar.disabled = !eng || !eng.diarization_switchable || busy === "file" || busy === "live" || eng.loading;
  const der = $("engine-der");
  der.checked = !!(eng && eng.der_profile);
  der.disabled = !eng || !eng.der_profile_switchable || busy === "file" || busy === "live" || eng.loading;
  const vp = $("engine-vp");
  vp.checked = !!(eng && eng.voiceprint);
  vp.disabled = !eng || !eng.voiceprint_switchable || busy === "file" || busy === "live" || eng.loading;
  vp.title = "声紋を事前登録するか、文字起こし中の発話に名前を付けると次回から氏名で出ます。";
  renderVoiceprint();
}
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
    $("meter-text").textContent = "-- dBFS";
    $("meter-warning").classList.add("hidden");
    quietSince = null; levelSince = null;
    return;
  }
  levelSince = levelSince || Date.now();
  const pos = (db) => Math.max(0, Math.min(100, (db + 60) / 60 * 100));
  meter.querySelector(".rms").style.width = pos(level.rms_dbfs) + "%";
  meter.querySelector(".peak").style.left = "calc(" + pos(level.peak_dbfs) + "% - 3px)";
  meter.classList.toggle("hot", level.peak_dbfs > -1);
  $("meter-text").textContent = `RMS ${level.rms_dbfs.toFixed(0)} / ピーク ${level.peak_dbfs.toFixed(0)} dBFS`;
  const warn = $("meter-warning");
  const now = Date.now();
  let message = null;
  if (level.age_seconds === null ? now - levelSince > 2000 : level.age_seconds > 1.5) message = "マイクから音声が届いていません（デバイスの接続とプライバシー設定を確認してください）。";
  else if (level.rms_dbfs < -60) {
    quietSince = quietSince || now;
    if (now - quietSince > 3000) message = "数秒間ほぼ無音です。ミュートや入力デバイスの選び間違いがないか確認してください。";
  } else quietSince = null;
  if (level.peak_dbfs > -1) message = "入力が大きすぎて音割れしています。マイクの音量を下げてください。";
  warn.classList.toggle("hidden", !message);
  warn.textContent = message || "";
}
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
  if (generation !== turnGeneration) { liveTimer = setTimeout(pollLive, 0); return; }  // まとめ方が変わった
  if (live.relabel_rev !== undefined && liveRev !== null && live.relabel_rev !== liveRev && (liveNext || liveTurnStable)) {
    // 話者の振り直しで表示済みの区間のラベルが変わった: 最初から受け取り直す
    liveRev = live.relabel_rev; liveNext = 0; liveSegs = []; liveTurns = []; liveTurnStable = 0;
    liveTimer = setTimeout(pollLive, 0); return;
  }
  if (live.relabel_rev !== undefined) liveRev = live.relabel_rev;
  renderLevel(live.level);
  if (live.state !== "idle") renderLive(live);
  const active = live.state === "running" || live.state === "stopping" || live.mictest;
  liveTimer = setTimeout(pollLive, active ? 200 : 1000);
}
function renderLiveTranscript(stable) {
  const open = stable === null ? (liveFinal ? null : liveTurnStable) : stable;
  fillTranscript($("live-transcript"), liveSegs, liveTurns, views.live, open !== null && open < liveTurns.length ? open : null);
}
function renderLive(live) {
  const activeLive = live.state === "running" || live.state === "stopping";
  if (liveCleared && !activeLive) {
    $("live-pause").disabled = true;
    $("live-stop").disabled = true;
    return;
  }
  // 区間は増えるだけ。発話は turn_since から後を受け取り直す（最後の 1 つが伸びる）。
  const sentFrom = liveTurnStable;
  const changed = live.segments.length > 0 || (live.turns || []).length > 0 && JSON.stringify(liveTurns.slice(sentFrom)) !== JSON.stringify(live.turns);
  liveSegs.push(...live.segments);
  if (live.turns) liveTurns.splice(sentFrom, liveTurns.length - sentFrom, ...live.turns);
  liveTurnStable = live.turns_stable ?? liveTurns.length;
  if (changed) renderLiveTranscript(live.state === "running" || live.state === "stopping" ? liveTurnStable : null);
  liveNext = live.next;
  const st = live.status || {};
  const running = live.state === "running";
  $("live-pause").disabled = !running;
  $("live-stop").disabled = !running;
  $("live-pause").dataset.paused = live.paused ? "1" : "0";
  $("live-pause").textContent = live.paused ? "再開" : "一時停止";
  const labels = {running: live.paused ? "一時停止中" : "文字起こし中", stopping: "停止中（残りを処理しています）…", done: "停止しました", failed: "失敗: " + (live.error || "")};
  $("live-status").textContent = (labels[live.state] || live.state) + (live.device ? "・" + live.device : "");
  const lag = live.lag_seconds ?? 0;
  const liveCards = [
    card("経過", clock(live.elapsed_seconds)), card("受け取った音声", clock(live.heard_seconds)),
    card("遅れ（最大）", `${fmtSec(lag)}（${fmtSec(live.max_lag_seconds)}）`, lag > 30 ? "warn" : ""),
    card("未処理", fmtSec(st.backlog_seconds)), card("取りこぼし", fmtSec(st.dropped_seconds)),
    card("縮退", ["なし", "部分処理を省略", "話者分離も省略"][live.shedding_level || 0] || "–"),
    card("ASR デバイス", st.asr_device || "–")];
  const speakers = live.speakers ?? identificationCounts(liveSegs).speakers;
  const identified = live.identified_segments ?? identificationCounts(liveSegs).identified_segments;
  if (speakers) liveCards.push(card("話者", speakers + " 人"));
  if (identified) liveCards.push(card("声紋で確定", identified + " 区間"));
  $("live-cards").replaceChildren(...liveCards);
  if ((live.state === "done" || live.state === "failed") && !liveFinal) {
    liveFinal = true;
    renderLiveTranscript(null);  // 最後の発話も確定（伸びる印を外す）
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

// --- レポート ---
$("report-text").addEventListener("change", (e) => { $("report-link").href = "/api/report" + (e.target.checked ? "?text=1" : ""); });

loadSystem(false);
refresh();
refreshTimer = setInterval(refresh, 1000);
pollLive();
bindTranscriptClicks("file-transcript");
bindTranscriptClicks("live-transcript");
</script>
</body>
</html>
"""
