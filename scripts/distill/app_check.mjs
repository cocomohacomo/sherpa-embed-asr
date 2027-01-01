// 話者モデルの実機確認: VDoc Studio を試験用のデータで起動し、画面の中からコアへ命令して、
// 文字起こし → 声の登録 → もう一度文字起こし、を行う。本文は出さない (話者・時刻・件数だけ)。
//   node app_check.mjs <試験用アプリのフォルダー> <asr フォルダー> <作業フォルダー(新規)> <reference.rttm|-> <音声> [<音声> ...]
// 最初の音声は rttm と比べ、A・B を登録して C を未登録のままにする。ほかの音声は一番長く話す人だけを登録する。
import { spawn, execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
const [APP, ASR, WD, RTTM, ...WAVS] = process.argv.slice(2), J = JSON.stringify, PORT = 9347, ENROLL = +(process.env.ENROLL ?? 1); // ENROLL: 一番長く話す人に登録する発話の数

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
if (existsSync(WD)) throw new Error("作業フォルダーが既にある");
mkdirSync(join(WD, "data"), { recursive: true }); mkdirSync(join(WD, "rec"));
const ps = (c) => execFileSync("powershell.exe", ["-NoProfile", "-Command", c], { encoding: "utf8", windowsHide: true }).trim();
if (ps("@(Get-Process desktop-asr -EA 0).Count") !== "0") { console.log("STOP VDoc が開いている"); process.exit(2); }
const t0 = Date.now();
const app = spawn(join(APP, "desktop-asr.exe"), [], { cwd: APP, stdio: "ignore", env: { ...process.env, SHERPA_EMBED_ASR_LIB: join(ASR, "sherpa_embed_asr.dll"), SHERPA_EMBED_ASR_ROOT: ASR,
  DESKTOP_ASR_DATA_DIR: join(WD, "data"), DESKTOP_ASR_RECORDING_DIR: join(WD, "rec"), DESKTOP_ASR_VOICEPRINT_STORE: join(WD, "voiceprints.oed"),
  DESKTOP_ASR_PATH_PROMPT: "1", WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${PORT}` } });
let gone = false; app.on("exit", (c) => { gone = c ?? -1; });
let ws, seq = 0; const pend = new Map();
const send = (method, params = {}) => new Promise((ok, ng) => { const id = ++seq; pend.set(id, (d) => (d.error ? ng(new Error(d.error.message)) : ok(d.result))); ws.send(J({ id, method, params })); });
const ev = async (expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? "eval"); return r.result.value; };
async function until(f, ms, what, gap = 200) { const end = Date.now() + ms; let last; for (;;) { if (gone !== false) throw new Error("アプリが終了した " + gone); try { const v = await f(); if (v) return v; } catch (e) { last = e.message; } if (Date.now() > end) throw new Error("待っても来ない: " + what + " " + (last ?? "")); await sleep(gap); } }
const run = async (command) => { const r = await ev(`window.__TAURI_INTERNALS__.invoke("execute_command",{command:${J(command)}})`); if (r.status !== "accepted") throw new Error(command.type + " 拒否 " + r.code + " " + r.message); };
const st = (k) => ev(`window.__T[${J(k)}] ?? null`);
const doc = async () => { await ev("delete window.__T.DocumentSnapshot"); await run({ type: "GetDocumentSnapshot" }); return (await until(() => st("DocumentSnapshot"), 15000, "文書")).document; };
const shot = async (n) => writeFileSync(join(WD, n + ".png"), Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
const proc = () => { const [cpu, peak] = ps(`$p=Get-Process -Id ${app.pid}; '{0} {1}' -f $p.TotalProcessorTime.TotalSeconds,($p.PeakWorkingSet64/1MB)`).split(" ").map(Number); return { cpu, peak }; };
let n = 0;
async function recognize(wav) {
  await run({ type: "NewProject", discardUnsaved: true }); await sleep(800);
  await run({ type: "ImportAudio", path: wav });
  await until(async () => (await doc()).audio, 120000, "取り込み");
  const out = join(WD, `${++n}.vdoc`); await run({ type: "SaveAs", path: out });
  await until(async () => existsSync(out) && (await st("StatusChanged"))?.status.save.state === "saved", 120000, "保存");
  const c0 = proc().cpu, t = Date.now(); await run({ type: "StartRecognition" });
  await until(async () => (await st("StatusChanged")).status.asr.state === "running", 60000, "認識の開始", 50);
  await until(async () => (await st("StatusChanged")).status.asr.state === "idle", 3600000, "認識の終わり", 300);
  const wall = (Date.now() - t) / 1000; await sleep(1500); const p = proc(), d = await doc(), sr = d.audio.sampleRate, name = new Map(d.speakers.map((s) => [s.id, s.name]));
  const segs = d.segments.map((s) => { const c = {}; for (const x of s.speakerSpans) { const k = name.get(x.speakerId) ?? "未割り当て"; c[k] = (c[k] ?? 0) + x.to - x.from; } return { start: s.start, end: s.end, n: [...s.text].length, one: s.speakerSpans.length <= 1, spk: Object.entries(c).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "未割り当て" }; });
  const by = {}; for (const s of segs) by[s.spk] = +((by[s.spk] ?? 0) + (s.end - s.start) / sr).toFixed(1);
  console.log(`${basename(wav)} #${n}: 長さ ${(d.audio.totalSamples / sr).toFixed(0)} 秒, 処理 ${wall.toFixed(1)} 秒, CPU ${(p.cpu - c0).toFixed(1)} 秒, 最大メモリ ${p.peak.toFixed(0)} MB, 発話 ${segs.length}, 文字 ${segs.reduce((a, s) => a + s.n, 0)}, 話者ごとの秒 ${J(by)}`);
  return { segs, sr };
}
const samples = (v) => (v?.profiles ?? []).reduce((a, p) => a + p.samples, 0);
async function enroll(displayName, from, to, sr) { // 同じ名前なら、その人に声を足す
  const old = (await st("VoiceprintsChanged"))?.voiceprints, before = samples(old);
  await run({ type: "EnrollVoiceprint", profileId: old?.profiles.find((p) => p.displayName === displayName)?.id ?? null, displayName, from, to });
  const v = await until(async () => { const v = (await st("VoiceprintsChanged"))?.voiceprints; return v && !v.working && samples(v) > before ? v : null; }, 20000, "登録 " + displayName);
  console.log("登録", displayName, ((to - from) / sr).toFixed(1), "秒, 登録数", v.profiles.length, J(v.profiles.map((p) => [p.displayName, p.samples, +p.seconds.toFixed(1)])));
}
const same = (x, y, sr) => { let m = 0, t = 0; const g = (l, a) => l.find((s) => s.start / sr <= a && a < s.end / sr)?.spk; const end = Math.max(...x.map((s) => s.end)) / sr, out = {}; for (let a = 0.25; a < end; a += 0.5) { const p = g(x, a), q = g(y, a); if (!p || !q) continue; const k = p + " → " + q; out[k] = (out[k] ?? 0) + 0.5; } return Object.fromEntries(Object.entries(out).sort((a, b) => b[1] - a[1]).slice(0, 15)); };
try {
  await until(async () => { const p = (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find((p) => p.type === "page" && p.url.startsWith("http://tauri.localhost")); if (!p) return false; const w = new WebSocket(p.webSocketDebuggerUrl); await new Promise((ok, ng) => { w.onopen = ok; w.onerror = ng; }); w.onmessage = (m) => { const d = JSON.parse(m.data); pend.get(d.id)?.(d); pend.delete(d.id); }; ws = w; return true; }, 90000, "画面");
  await until(() => ev("document.querySelectorAll('button').length>3"), 60000, "ボタン");
  await ev(`(()=>{const I=window.__TAURI_INTERNALS__;window.__T={};window.__N=[];const id=I.transformCallback(r=>{const m=r?.message??r;if(m&&m.type){window.__T[m.type]=m;if(m.type==='Notice')window.__N.push(m.level+' '+m.code+' '+m.message)}});return I.invoke('subscribe_events',{onEvent:'__CHANNEL__:'+id}).then(()=>true)})()`);
  await until(async () => (await st("StatusChanged"))?.status.engines.live === "ready", 120000, "音声認識の準備");
  console.log("起動から準備まで", ((Date.now() - t0) / 1000).toFixed(1), "秒"); await shot("home");
  await run({ type: "SetAsrSettings", english: null, normalize: null, speakers: true, suggestTerms: null }); await sleep(3000);
  await until(async () => (await st("StatusChanged"))?.status.engines.live === "ready", 120000, "音声認識の準備 (話者)");
  const ref = RTTM === "-" ? [] : readFileSync(RTTM, "utf8").trim().split(/\r?\n/).map((l) => l.split(/\s+/)).map((c) => ({ s: +c[3], e: +c[3] + +c[4], spk: c[7] }));
  for (const [i, wav] of WAVS.entries()) {
    const a = await recognize(wav);
    const score = (r) => r.segs.map((s) => { const m = (s.start + s.end) / 2 / r.sr; return (ref.find((x) => x.s <= m && m <= x.e)?.spk ?? "?") + "=" + s.spk; }).join(", ");
    if (i === 0 && ref.length) {
      console.log("  正解=結果:", score(a));
      for (const k of ["A", "B"]) { const x = ref.find((r) => r.spk === k); await enroll("登録" + k, Math.round(x.s * a.sr), Math.round(x.e * a.sr), a.sr); }
      const b = await recognize(wav); console.log("  登録後 正解=結果:", score(b));
    } else {
      const tot = {}; for (const s of a.segs) if (s.spk !== "未割り当て" && !s.spk.startsWith("登録")) tot[s.spk] = (tot[s.spk] ?? 0) + s.end - s.start;
      const top = Object.entries(tot).sort((x, y) => y[1] - x[1])[0]?.[0]; if (!top) continue;
      const c = a.segs.filter((s) => s.spk === top && s.one && s.end - s.start >= 4 * a.sr).sort((x, y) => y.end - y.start - x.end + x.start);
      let ok = 0; for (const s of c.slice(0, 12)) { if (ok >= ENROLL) break; try { await enroll("登録X", s.start, Math.min(s.end, s.start + 30 * a.sr), a.sr); ok++; } catch (e) { console.log("  登録できない区間:", e.message); } }
      if (ok) { const b = await recognize(wav); console.log("  登録した人:", top, "/ 登録前 → 登録後 (秒):", J(same(a.segs, b.segs, a.sr))); }
    }
    await shot("doc" + i);
  }
} catch (e) { console.log("NG", e.message); try { await shot("fail"); } catch {} }
try { const q = await ev("window.__N"); console.log("知らせ:", J([...new Set(q)].slice(0, 12))); await run({ type: "NewProject", discardUnsaved: true }); } catch {}
if (gone === false) { ps(`[void](Get-Process -Id ${app.pid}).CloseMainWindow()`); for (let i = 0; i < 150 && gone === false; i++) await sleep(100); if (gone === false) { console.log("普通に閉じないので、この試験で起動した分だけ終了"); app.kill(); await sleep(1000); } else console.log("普通に終了", gone); }
process.exit(0);
