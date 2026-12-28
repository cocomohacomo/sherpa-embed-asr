// VDoc Studio 実機試験の共通部。画面は WebView2 の CDP で操作する。
// 終わらせるのは、ここから起動した desktop-asr と再生用の powershell だけ。既存の文書は上書きしない。
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync, closeSync, existsSync, fstatSync, mkdirSync, openSync, readFileSync, readSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { connect as tcp } from "node:net";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { inflateRawSync } from "node:zlib";

export const R = dirname(fileURLToPath(import.meta.url)), A = join(R, "audio7b"), S = JSON.stringify;
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const META = existsSync(join(A, "meta.json")) ? JSON.parse(readFileSync(join(A, "meta.json"), "utf8")) : null;
const walk = (d) => (existsSync(d) ? readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)])) : []);
// 使い方: node v7x.mjs <zip フォルダー名> <回の名前> [試験名,...]
const [ZIP, TAG, ONLY] = process.argv.slice(2);
export const EXE = join(R, ZIP, readdirSync(join(R, ZIP)).find((n) => /portable$/.test(n)), "desktop-asr.exe"), DATA = join(dirname(EXE), "data");
export const WD = join(R, "work", TAG); const LOG = join(R, "logs", TAG + ".txt"), OUT = join(R, "logs", TAG + ".json");
if (!existsSync(EXE)) { console.log("STOP exe が無い " + EXE); process.exit(2); }
if (existsSync(WD) || existsSync(LOG)) { console.log("STOP 同じ名前の回がある " + TAG); process.exit(2); }
mkdirSync(WD, { recursive: true });
export const say = (...a) => { const l = `[${new Date().toISOString().slice(11, 19)}Z] ` + a.map((x) => (typeof x === "string" ? x : S(x))).join(" "); console.log(l); appendFileSync(LOG, l + "\n"); };
export const res = { exe: EXE, tag: TAG, state: "開始", checks: {}, steps: {} };
export const save = () => writeFileSync(OUT, JSON.stringify(res, null, 1));

// ---- 文書 (.vdoc = zip / zip64)。大きくても必要な所だけ読む
export function readDoc(f) {
  const fd = openSync(f, "r"), size = fstatSync(fd).size, rd = (o, n) => { const b = Buffer.alloc(n); readSync(fd, b, 0, n, o); return b; };
  try {
    const tl = Math.min(size, 70000), t = rd(size - tl, tl); let e = tl - 22; while (e >= 0 && t.readUInt32LE(e) !== 0x06054b50) e--; if (e < 0) throw new Error("zip ではない " + f);
    let n = t.readUInt16LE(e + 10), cs = t.readUInt32LE(e + 12), co = t.readUInt32LE(e + 16);
    if ((n === 0xffff || co === 0xffffffff || cs === 0xffffffff) && t.readUInt32LE(e - 20) === 0x07064b50) { const z = rd(Number(t.readBigUInt64LE(e - 12)), 56); n = Number(z.readBigUInt64LE(32)); cs = Number(z.readBigUInt64LE(40)); co = Number(z.readBigUInt64LE(48)); }
    const b = rd(co, cs), j = {}, files = []; let p = 0;
    for (let i = 0; i < n; i++) {
      const m = b.readUInt16LE(p + 10), nl = b.readUInt16LE(p + 28), xl = b.readUInt16LE(p + 30), name = b.toString("utf8", p + 46, p + 46 + nl);
      let c = b.readUInt32LE(p + 20), u = b.readUInt32LE(p + 24), o = b.readUInt32LE(p + 42);
      for (let q = p + 46 + nl; q < p + 46 + nl + xl; q += 4 + b.readUInt16LE(q + 2)) if (b.readUInt16LE(q) === 1) { let k = q + 4; const g = () => { const v = Number(b.readBigUInt64LE(k)); k += 8; return v; }; if (u === 0xffffffff) u = g(); if (c === 0xffffffff) c = g(); if (o === 0xffffffff) o = g(); }
      files.push({ name, size: u });
      if (/\.json$/.test(name) && u < 3e8) { const h = rd(o, 30), r = rd(o + 30 + h.readUInt16LE(26) + h.readUInt16LE(28), c); j[name] = JSON.parse((m === 8 ? inflateRawSync(r) : r).toString("utf8")); }
      p += 46 + nl + xl + b.readUInt16LE(p + 32);
    }
    const pr = j["project.json"], names = new Map((j["speakers/speakers.json"]?.speakers ?? []).map((s) => [s.id, s.name])), T = (x) => +(x / pr.sampleRate).toFixed(3);
    return { bytes: size, files, json: j, audio: pr.audio ?? null, audioSec: pr.audio ? +(pr.audio.frames / pr.audio.sampleRate).toFixed(3) : null, speakers: [...names.values()],
      segs: (j["transcript/transcript.json"]?.segments ?? []).map((s) => ({ id: s.id, start: T(s.start), end: T(s.end), text: s.text, speaker: (s.speakers ?? []).map((x) => names.get(x.speaker) ?? x.speaker).join("・") })) };
  } finally { closeSync(fd); }
}

// ---- 画面
const FIND = `(q)=>{const v=e=>{const r=e.getBoundingClientRect();return r.width>0&&r.height>0};const t=e=>(e.innerText||'').trim().replace(/\\s+/g,' ').replace(/^✓ ?/,'');const a=e=>e.getAttribute('aria-label')||e.title||'';
 const all=[...document.querySelectorAll('button,[role=button],[role=menuitem],[role=tab],[role=option],[role=radio],a,label,summary')].filter(v);
 const d=[...document.querySelectorAll('[role=dialog],[role=alertdialog]')].filter(v).pop();
 for(const s of d?[all.filter(e=>d.contains(e)),all]:[all]){const f=s.find(e=>t(e)===q)||s.find(e=>a(e)===q)||s.find(e=>a(e).startsWith(q))||s.find(e=>t(e).startsWith(q));if(f)return f}}`;
const POS = (x, any) => `(()=>{const e=${x};if(!e||(e.disabled&&!${!!any}))return null;e.scrollIntoView({block:'center',inline:'center'});const r=e.getBoundingClientRect();return {x:r.x+Math.min(r.width/2,60),y:r.y+Math.min(r.height/2,14)}})()`;
export const FULL = `document.body.innerText.replace(/\\n+/g,' | ')`;
const SEGS = `[...document.querySelectorAll('[data-segment]')].map(e=>({id:e.dataset.segment,text:(()=>{const c=e.cloneNode(true);c.querySelectorAll('[data-nontext],button').forEach(x=>x.remove());return c.textContent})()}))`;
const PORT = 9333; let ws, seq = 0, app = null; const pend = new Map();
export const pid = () => app?.pid, isGone = () => !app || app.gone;
export const send = (method, params = {}) => new Promise((ok, ng) => { const n = ++seq, t = setTimeout(() => { pend.delete(n); ng(new Error("CDP timeout " + method)); }, 30000); pend.set(n, (d) => { clearTimeout(t); d.error ? ng(new Error(d.error.message)) : ok(d.result); }); ws.send(S({ id: n, method, params })); });
export const ev = async (expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? "eval"); return r.result.value; };
export async function until(f, ms, what, gap = 120) { const end = Date.now() + ms; let last; for (;;) { try { const v = await f(); if (v) return v; } catch (e) { last = e.message; } if (isGone()) throw new Error("アプリが終了している (" + what + ")"); if (Date.now() > end) throw new Error("待っても現れない: " + what + (last ? " / " + last : "")); await sleep(gap); } }
export const text = () => ev(FULL), has = (t, ms = 20000) => until(() => ev(`document.body.innerText.includes(${S(t)})`), ms, t), hasnt = (t, ms = 20000) => until(() => ev(`!document.body.innerText.includes(${S(t)})`), ms, "消える: " + t);
export const seen = (t) => ev(`document.body.innerText.includes(${S(t)})`), segs = () => ev(SEGS);
export const btn = (q) => ev(`(()=>{const e=(${FIND})(${S(q)});return e?{label:e.getAttribute('aria-label')||e.title||e.innerText,disabled:!!e.disabled,checked:e.getAttribute('aria-checked')}:null})()`);
export const ready = (q, ms = 30000) => until(async () => { const b = await btn(q); return b && !b.disabled ? b : null; }, ms, "押せる「" + q + "」");
async function mouse(p, n = 1) { const t = Date.now(); for (let c = 1; c <= n; c++) for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x: p.x, y: p.y, button: "left", clickCount: c }); return t; }
export const click = async (q, ms = 15000) => mouse(await until(() => ev(POS(`(${FIND})(${S(q)})`)), ms, "押せる「" + q + "」"));
export const css = async (sel, n = 1, ms = 15000) => mouse(await until(() => ev(POS(`document.querySelector(${S(sel)})`)), ms, sel), n);
export const jsel = async (expr, n = 1, ms = 15000) => mouse(await until(() => ev(POS(expr)), ms, expr.slice(0, 80)), n);
const VK = { Enter: 13, Escape: 27, End: 35, Home: 36, Tab: 9, Backspace: 8, Delete: 46, ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, PageUp: 33, PageDown: 34, Space: 32, F2: 113, F3: 114, F8: 119, "[": 219, "]": 221, "/": 191, ",": 188 };
export async function key(k, times = 1, repeat = false) {
  const parts = k.split("+"), name = parts.pop(), modifiers = parts.reduce((m, p) => m | { Alt: 1, Ctrl: 2, Shift: 8 }[p], 0), ch = name === "Space" ? " " : name;
  const code = name.length === 1 ? (/\d/.test(name) ? "Digit" + name : /[a-z]/i.test(name) ? "Key" + name.toUpperCase() : { "[": "BracketLeft", "]": "BracketRight", "/": "Slash", ",": "Comma" }[name]) : name;
  const base = { key: ch, code, windowsVirtualKeyCode: VK[name] ?? name.toUpperCase().charCodeAt(0), modifiers }, plain = !(modifiers & 3) && (name === "Enter" ? "\r" : ch.length === 1 ? ch : undefined);
  for (let i = 0; i < times; i++) { await send("Input.dispatchKeyEvent", { type: "keyDown", ...base, autoRepeat: repeat && i > 0, ...(plain ? { text: plain } : {}) }); if (!repeat || i === times - 1) await send("Input.dispatchKeyEvent", { type: "keyUp", ...base }); }
}
export const type = (t) => send("Input.insertText", { text: t });
export async function path(p) { // DESKTOP_ASR_PATH_PROMPT の入力欄
  await until(() => ev("!!document.querySelector('[role=dialog] input')"), 15000, "パスの入力欄"); await sleep(300);
  await ev("(()=>{const i=[...document.querySelectorAll('[role=dialog]')].map(d=>d.querySelector('input:not([type=file])')).filter(Boolean).pop();i.focus();i.select()})()"); await type(p); await sleep(200); await key("Enter");
}
export async function setInput(sel, v) { await ev(`(()=>{const i=document.querySelector(${S(sel)});i.focus();i.select?.()})()`); await type(v); await sleep(100); }
export const select = (sel, v) => ev(`(()=>{const e=document.querySelector(${S(sel)});if(!e)return false;const p=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set;p.call(e,${S(v)});e.dispatchEvent(new Event('change',{bubbles:true}));return true})()`);
export async function shot(n) { try { const r = await send("Page.captureScreenshot", { format: "png" }); const d = join(R, "shots", TAG); mkdirSync(d, { recursive: true }); writeFileSync(join(d, n + ".png"), Buffer.from(r.data, "base64")); } catch {} return n; }
export const notices = () => ev(`[...document.querySelectorAll('[title^="内部コード: "]')].map(e=>({code:e.title.replace('内部コード: ',''),text:e.innerText.trim().replace(/\\s+/g,' ')}))`);
export const notice = (re, ms = 60000) => until(async () => (await notices()).find((n) => re.test(n.code)), ms, "通知 " + re);
export async function dismiss() { for (let i = 0; i < 12; i++) { const ok = await ev(`(()=>{const e=document.querySelector('[title^="内部コード: "]');if(!e)return false;[...e.querySelectorAll('button')].pop().click();return true})()`); if (!ok) break; await sleep(80); } }
export const saveState = () => ev(`(()=>{const L=document.body.innerText.split(/\\n+/).map(s=>s.trim());return L.find(s=>/^(保存済み|未保存|保存中|保存に失敗)$/.test(s))||null})()`);
export const stateIs = (s, ms = 60000) => until(async () => (await saveState()) === s, ms, "保存の状態 " + s, 40);

// ---- 起動・終了
export const ps = (c, env = {}, timeout = 60000) => { const r = spawnSync("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "[Console]::OutputEncoding=[Text.Encoding]::UTF8;" + c], { encoding: "utf8", windowsHide: true, timeout, env: { ...process.env, ...env } }); return ((r.stdout ?? "") + (r.stderr ?? "")).trim(); };
const busy = () => new Promise((r) => { const s = tcp(PORT, "127.0.0.1"); s.on("connect", () => { s.destroy(); r(true); }); s.on("error", () => r(false)); });
export async function launch(...args) { return start(EXE, ...args); }
launch.with = (exe, ...args) => start(exe, ...args);
async function start(exe, ...args) {
  if (!isGone()) throw new Error("前のアプリが動いている");
  for (const end = Date.now() + 40000; await busy(); ) { if (Date.now() > end) throw new Error("前の画面のポートが空かない"); await sleep(300); }
  const c = spawn(exe, args, { env: { ...process.env, WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${PORT}`, DESKTOP_ASR_PATH_PROMPT: "1" }, detached: true, stdio: "ignore", cwd: dirname(exe) }), a = { pid: c.pid, gone: false };
  app = a; c.on("exit", (code) => { a.gone = true; a.code = code; a.at = Date.now(); }); c.on("error", () => { a.gone = true; }); c.unref();
  await attach(); await until(() => ev("document.querySelectorAll('button').length>3"), 60000, "最初の画面"); say("起動", c.pid, ...args.map((x) => basename(x)));
}
const connect = async (page) => { const w = new WebSocket(page.webSocketDebuggerUrl); await new Promise((ok, ng) => { w.onopen = ok; w.onerror = () => ng(new Error("CDP に接続できない")); }); w.onmessage = (m) => { const d = JSON.parse(m.data); pend.get(d.id)?.(d); pend.delete(d.id); }; return w; };
// 小窓と主の画面は題が同じなので、画面の役割 (data-window) で選ぶ
export async function attach(mini = false) {
  await until(async () => { for (const p of await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()) { if (p.type !== "page" || !p.url.startsWith("http://tauri.localhost")) continue; const w = await connect(p), before = ws; ws = w; const role = await ev("document.documentElement.dataset.window ?? null").catch(() => null); if (role === (mini ? "recorder" : "main")) { before?.close(); return true; } ws = before; w.close(); } return false; }, 90000, "アプリの画面", 300);
}
export const exited = async (ms = 20000) => { const end = Date.now() + ms; while (!app.gone && Date.now() < end) await sleep(100); return app.gone; };
export async function kill() { const t = Date.now(); process.kill(app.pid, "SIGKILL"); const ok = await exited(10000); say("強制終了", app.pid, ok); if (!ok) throw new Error("強制終了できない"); await sleep(1500); return t; }
// 主のウィンドウの × と同じ WM_CLOSE (ミニウィンドウがあっても主の方へ送る)
const WC = `Add-Type -TypeDefinition 'using System;using System.Text;using System.Runtime.InteropServices;public class W{public delegate bool P(IntPtr h,IntPtr l);[DllImport("user32.dll")]public static extern bool EnumWindows(P p,IntPtr l);[DllImport("user32.dll")]public static extern uint GetWindowThreadProcessId(IntPtr h,out uint p);[DllImport("user32.dll",CharSet=CharSet.Unicode)]public static extern int GetWindowText(IntPtr h,StringBuilder s,int n);[DllImport("user32.dll")]public static extern bool IsWindowVisible(IntPtr h);[DllImport("user32.dll")]public static extern bool PostMessage(IntPtr h,uint m,IntPtr w,IntPtr l);public static string Go(uint pid,bool send){string r="";EnumWindows((h,l)=>{uint p;GetWindowThreadProcessId(h,out p);if(p==pid&&IsWindowVisible(h)){var s=new StringBuilder(300);GetWindowText(h,s,300);var t=s.ToString();r+="["+t+"]";if(send&&t.Contains("VDoc Studio")&&!t.StartsWith("\\u9332\\u97f3 \\u2014"))PostMessage(h,16,IntPtr.Zero,IntPtr.Zero);}return true;},IntPtr.Zero);return r;}}';`;
export const wmClose = () => ps(`${WC}[W]::Go(${app.pid},$true)`), windows = () => ps(`${WC}[W]::Go(${app.pid},$false)`);
// 主のウィンドウ (小窓ではない方) を最小化する・戻す。変えた後の題を返す
export const minimize = (on) => ps(`Add-Type -TypeDefinition 'using System;using System.Text;using System.Runtime.InteropServices;public class M{public delegate bool P(IntPtr h,IntPtr l);[DllImport("user32.dll")]public static extern bool EnumWindows(P p,IntPtr l);[DllImport("user32.dll")]public static extern uint GetWindowThreadProcessId(IntPtr h,out uint p);[DllImport("user32.dll",CharSet=CharSet.Unicode)]public static extern int GetWindowText(IntPtr h,StringBuilder s,int n);[DllImport("user32.dll")]public static extern bool IsWindowVisible(IntPtr h);[DllImport("user32.dll")]public static extern bool ShowWindow(IntPtr h,int c);public static string T(IntPtr h){var s=new StringBuilder(300);GetWindowText(h,s,300);return s.ToString();}public static IntPtr Main(uint pid){IntPtr r=IntPtr.Zero;EnumWindows((h,l)=>{uint p;GetWindowThreadProcessId(h,out p);var t=T(h);if(p==pid&&IsWindowVisible(h)&&t.Contains("VDoc")&&!t.StartsWith("\\u9332\\u97f3 \\u2014"))r=h;return true;},IntPtr.Zero);return r;}}';$h=[M]::Main(${app.pid});[void][M]::ShowWindow($h,${on ? 6 : 9});Start-Sleep -m 1200;[M]::T($h)`);
export async function close() { // 普通に閉じる。確認が出たら「保存せずに終了」、最後は自分が起動した pid だけ強制終了
  if (isGone()) return "終了済み"; wmClose(); if (await exited(6000)) return "普通に終了";
  try { if (await seen("アプリを終了しますか")) { await click((await btn("保存せずに終了")) ? "保存せずに終了" : "終了する"); if (await exited(20000)) return "確認のうえ終了"; } } catch {}
  if (await exited(15000)) return "普通に終了 (遅い)"; await kill(); return "強制終了";
}
export const mem = () => { const a = ps(`$all=Get-CimInstance Win32_Process|select ProcessId,ParentProcessId;$ids=@(${app.pid});do{$n=$ids.Count;$ids=@($ids)+@($all|?{$ids -contains $_.ParentProcessId -and $ids -notcontains $_.ProcessId}|%{$_.ProcessId})}while($ids.Count -gt $n);$p=Get-Process -Id ${app.pid};$w=Get-Process -Id $ids -EA 0;'{0} {1} {2} {3} {4}' -f [int]($p.PrivateMemorySize64/1MB),[int](($w|measure PrivateMemorySize64 -Sum).Sum/1MB),$p.Threads.Count,$p.HandleCount,[int]$p.CPU`).split(/\s+/).map(Number); return { appMB: a[0], treeMB: a[1], threads: a[2], handles: a[3], cpuSec: a[4] }; };

// ---- よく使う流れ
export async function importWav(wav, doc) { await ready("音声を選ぶ", 60000); await sleep(1200); await click("音声を選ぶ"); await path(wav); await has("デコード確認済み", 180000); if (join(dirname(wav), basename(wav).replace(/\.[^.]+$/, ".vdoc")) !== doc) { await click("別の保存先を選ぶ"); await path(doc); await until(() => ev(`[...document.querySelectorAll('dd')].some(e=>e.innerText.trim()===${S(doc)})`), 8000, "保存先の表示"); } await click("取り込んで編集を始める"); await until(async () => (await seen(basename(doc))) && (await btn("文字起こし（")), 180000, "取り込み"); await stateIs("保存済み", 180000); await until(() => existsSync(doc), 30000, "文書 " + doc); await stateIs("保存済み", 180000); await sleep(300); }
export const opened = async (doc, ms = 90000) => { await until(async () => (await seen(basename(doc))) && !!(await saveState()), ms, "開いた文書 " + basename(doc)); await sleep(700); };
export const asrRunning = async () => !!(await btn("文字起こしを停止"));
export async function recognize(ms, q = "文字起こし（") { const t = Date.now(); await ready(q, 60000); await click(q); await until(asrRunning, 60000, "認識の開始", 50); await until(async () => !(await asrRunning()) && (await seen("認識停止")), ms, "認識の完了", 400); return +((Date.now() - t) / 1000).toFixed(1); }
export async function saved() { await sleep(1500); if ((await saveState()) !== "保存済み") { if ((await saveState()) !== "保存中") await click("保存（"); await stateIs("保存済み", 120000); } await sleep(400); }
let player = null;
export function play(wav) { stopPlay(); player = spawn("powershell.exe", ["-NoProfile", "-Command", "$p=New-Object Media.SoundPlayer $env:W;$p.PlayLooping();while($true){Start-Sleep 5}"], { windowsHide: true, stdio: "ignore", env: { ...process.env, W: wav } }); }
export function stopPlay() { try { player?.kill(); } catch {} player = null; }
export async function record() { // ホームから PC の音で録音を始める
  const b = await ready("PC の音", 40000); if (b.checked !== "true") { await click("PC の音"); await until(async () => (await btn("PC の音")).checked === "true", 10000, "PC の音の選択"); } await sleep(1500);
  await click("録音を開始"); await until(() => btn("録音を止める"), 30000, "録音の開始", 50); return Date.now();
}
export const recoveries = () => ev(`[...document.querySelectorAll('section[aria-label="残った録音と編集"] li')].map(e=>e.innerText.trim().replace(/\\s+/g,' '))`);
// 残った録音・編集の一覧のうち、名前が一致する1件だけを押す (前の試験の残りには触れない)
export const recovery = (name, label) => jsel(`[...document.querySelectorAll('section[aria-label="残った録音と編集"] li')].filter(e=>e.innerText.includes(${S(name)})).flatMap(e=>[...e.querySelectorAll('button')]).find(b=>b.innerText.trim()===${S(label)})`);
// 発話の末尾 (at を渡せばその文字位置) へキャレットを置く。Home・End は表示上の行で動くので使わない
export async function caretAt(i, at = Infinity) {
  const E = `document.querySelectorAll('[data-segment]')[${i}]`;
  await ev(`${E}.scrollIntoView({block:'center'})`); await sleep(150);
  await jsel(`(()=>{const q=[...${E}.getClientRects()].filter(x=>x.width>8)[0];return {disabled:false,scrollIntoView(){},getBoundingClientRect:()=>({x:q.x,y:q.y,width:q.width/2,height:q.height})}})()`); await sleep(200);
  const ok = await ev(`(()=>{const e=${E},w=document.createTreeWalker(e,NodeFilter.SHOW_TEXT),t=[];for(let n;n=w.nextNode();)if(n.length&&!n.parentElement.closest('[data-nontext],button'))t.push(n);let o=${at};for(const [i,n] of t.entries()){if(o<=n.length||i===t.length-1){getSelection().collapse(n,Math.min(o,n.length));break}o-=n.length}return e.contains(getSelection().focusNode)&&document.activeElement!==document.body})()`);
  if (!ok) throw new Error("キャレットを置けない " + i); await sleep(100);
}
// 発話から離れて打ちかけを確定する (Enter は改段落になった)
export async function vol(percent) { // 音量のつまみ
  await click("音量: "); await until(() => ev("!!document.querySelector('input[type=range][aria-label^=音量]')"), 8000, "音量のつまみ"); await ev(`(()=>{const e=document.querySelector('input[type=range][aria-label^=音量]');Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(e,'${percent}');e.dispatchEvent(new Event('input',{bubbles:true}))})()`); await sleep(300); await key("Escape"); await sleep(200);
}
export const commit = async () => { await ev("document.activeElement?.blur()"); await sleep(250); };
export async function editSeg(i, add) { await caretAt(i); await type(add); await commit(); await until(async () => (await segs())[i]?.text.includes(add), 10000, "編集の反映"); }
export const logLines = () => { const f = join(DATA, "logs", "desktop-asr.log"); return existsSync(f) ? readFileSync(f, "utf8").split(/\r?\n/).filter(Boolean) : []; };
export { walk, statSync, existsSync, join, basename };

// ---- 試験の回し方
export const check = (o) => { Object.assign((res.checks[cur] ??= {}), o); };
let cur;
export async function step(k, f) {
  if (ONLY && !ONLY.split(",").includes(k)) return; cur = k; say("== " + k); res.state = "試験中 " + k; const t = Date.now(), r = (res.steps[k] = {});
  try { await f(r); } catch (e) { r.error = e.message; check({ 最後まで進んだ: false }); try { r.screen = (await text()).slice(0, 3000); r.notices = await notices(); await shot("fail-" + k); } catch {} }
  stopPlay(); try { r.closed = await close(); } catch (e) { r.closeError = e.message; }
  r.sec = Math.round((Date.now() - t) / 1000); const c = res.checks[k] ?? {}; r.ok = !r.error && Object.keys(c).length > 0 && Object.values(c).every(Boolean); save(); say(r.ok ? "PASS" : "NG", k, r.sec + "秒", c, r.error ?? "");
}
export async function finish() { stopPlay(); res.log = logLines().filter((x) => !/ (持ち運び版:|ASR: )/.test(x)).slice(-400); res.state = "完了"; save(); say("完了", Object.fromEntries(Object.entries(res.steps).map(([k, v]) => [k, v.ok]))); process.exit(0); }
for (const n of ["uncaughtException", "unhandledRejection"]) process.on(n, async (e) => { say("想定外", e?.stack ?? String(e)); res.state = "想定外のエラー"; save(); stopPlay(); try { if (app && !app.gone) process.kill(app.pid, "SIGKILL"); } catch {} process.exit(3); });
if (ps("@(Get-Process desktop-asr -EA 0).Count") !== "0") { say("STOP ほかの desktop-asr が動いている"); process.exit(2); }
save();
