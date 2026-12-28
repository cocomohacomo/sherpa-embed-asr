// 3 時間 15 分の録音 (5-1・5-2・AUD-DEVICE-07) と、保存・開き直し・再生。PC の音だけを録る
import { A, DATA, WD, asrRunning, btn, caretAt, check, click, close, commit, dismiss, editSeg, ev, finish, join, jsel, launch, mem, minimize, notices, opened, path, play, readDoc, record, recoveries, saveState, say, seen, segs, shot, sleep, stateIs, statSync, step, stopPlay, until, vol, walk, windows } from "./v7-lib.mjs";
import { spawnSync } from "node:child_process";
// 録音の前に、直した台本だけを先に回す (BEFORE=0 で省く)
if (process.env.BEFORE !== "0") for (const [f, only] of [["v7-u", "EDIT,REPL"], ["v7-n1", "MEET,MEETOFF"], ["v7-b", "ASR03,ED03,ED04"], ["v7-c", "ED15"], ["v7-n", "APPSHARE"]]) { say("先に", f, only); spawnSync(process.execPath, [f + ".mjs", process.argv[2], "r82b-" + f.slice(2), only], { windowsHide: true, stdio: "ignore" }); await sleep(5000); }
const MIN = Number(process.env.REC_MIN ?? 195), DOC = join(WD, "long.vdoc"), GB = (n) => +(n / 1073741824).toFixed(3);
const note = (r, k, t0) => { const m = mem(), rec = walk(join(DATA, "recordings")).reduce((s, f) => s + statSync(f).size, 0); const x = [k, Math.round((Date.now() - t0) / 1000), m.appMB, m.treeMB, m.threads, m.handles, m.cpuSec, GB(rec)]; r.mem.push(x); say("計測", x); };
const frame = async () => { const t = Date.now(); await ev("new Promise(r=>setTimeout(()=>r(1),0))"); return Date.now() - t; };
await step("LONG", async (r) => {
  r.memCols = ["時点", "経過秒", "アプリMB", "合計MB", "スレッド", "ハンドル", "CPU秒", "録音GB"]; r.mem = []; r.lag = []; r.n = []; r.edits = [];
  await launch(); play(join(A, "quiet.wav")); await sleep(1000); const t0 = await record();
  for (let m = 1; m <= MIN; m++) {
    await sleep(Math.max(0, t0 + m * 60000 - Date.now())); if (!(await btn("録音を止める"))) throw new Error(m + " 分で録音が止まっていた");
    const g = await frame(), t = Date.now(), n = (await segs()).length; r.lag.push([m, g, Date.now() - t]);
    if (m % 10 === 0 || m === 1) { note(r, m + "分", t0); r.n.push([m, n]); }
    if (m % 30 === 5) { const w = `直${m}`, e = Date.now(); await editSeg(1, w); r.edits.push([w, Date.now() - e]); }
    if (m === 20) { r.min = minimize(true); await sleep(120000); r.back = minimize(false); check({ 最小化しても録音が続く: !!(await btn("録音を止める")) }); }
  }
  r.windows = windows(); const t1 = await click("録音を止める"); await until(async () => !(await btn("録音を止める")), 120000, "停止", 50); r.stopMs = Date.now() - t1; r.recSec = (t1 - t0) / 1000; stopPlay(); note(r, "停止", t0); await shot("stopped"); await until(async () => !(await asrRunning()) && (await seen("認識停止")), 1800000, "残りの認識"); await sleep(5000); r.live = (await segs()).length;
  const t2 = Date.now(); await click("保存（"); await path(DOC); await stateIs("保存済み", 1800000); r.saveSec = (Date.now() - t2) / 1000; r.notices = await notices(); const d = readDoc(DOC); r.doc = { GB: GB(d.bytes), audio: d.audio, audioSec: d.audioSec, segs: d.segs.length, last: d.segs.at(-1) }; say("保存", r.doc);
  r.maxLag = r.lag.reduce((a, x) => [Math.max(a[0], x[1]), Math.max(a[1], x[2])], [0, 0]); r.lag = r.lag.filter((x) => x[1] > 500 || x[2] > 1000 || x[0] % 30 === 0);
  const cover = new Set(d.segs.map((s) => Math.floor(s.start / 60))); r.emptyMinutes = Array.from({ length: Math.floor(d.audioSec / 60) }, (_, i) => i).filter((i) => !cover.has(i));
  check({ 録音がすべて残る: Math.abs(d.audioSec - r.recSec) < 3, "話した最後まで文字がある": d.segs.at(-1).end > d.audioSec - 20, "文字の無い 1 分が無い": r.emptyMinutes.length === 0, "録音中の編集がすべて残る": r.edits.every(([w]) => d.segs.some((s) => s.text.includes(w))), "画面が固まらない": r.maxLag[0] < 5000 && r.maxLag[1] < 5000, "停止が 10 秒以内": r.stopMs < 10000 });
  const at = (k) => r.mem.find((x) => x[0] === k), a = at("10分") ?? r.mem[0], z = r.mem.filter((x) => /^\d+分$/.test(x[0])).at(-1); r.growMBperHour = +(((z[3] - a[3]) / Math.max(1, z[1] - a[1])) * 3600).toFixed(1);
});
await step("REOPEN", async (r) => {
  const d = readDoc(DOC), t = Date.now(); await launch(DOC); await opened(DOC, 600000); r.openSec = (Date.now() - t) / 1000; r.save = await saveState(); r.mem = mem(); check({ 開き直せる: (await segs()).length > 0, 復旧の案内が出ない: !(await recoveries()).some((x) => x.includes("\\long.vdoc")) });
  const pos = () => ev("(()=>{const m=document.body.innerText.match(/\\d\\d:\\d\\d(?::\\d\\d)?\\.\\d+/);return m?m[0].split(':').reduce((a,x)=>a*60+Number(x),0):null})()"); await vol(5); r.play = [];
  for (const want of [0, d.audioSec * 0.95, d.audioSec - 30]) { const i = d.segs.reduce((b, s, k) => (Math.abs(s.start - want) < Math.abs(d.segs[b].start - want) ? k : b), 0), id = d.segs[i].id; await ev(`document.querySelector('[data-segment="${id}"]')?.scrollIntoView({block:'center'})`); await sleep(600); await jsel(`(()=>{const q=document.querySelector('[data-segment="${id}"]');const r=[...q.getClientRects()].pop();return {scrollIntoView(){},getBoundingClientRect:()=>r}})()`); await sleep(300); await click("再生（"); await sleep(3000); const at = await pos(); await click("一時停止（"); await click("停止", 1500).catch(() => 0); r.play.push([d.segs[i].start, d.segs[i].end, at]); }
  check({ "先頭・終わり近く・末尾を再生できる": r.play.every(([s, e, p]) => p !== null && p > s && p < e + 6) }); await shot("reopened");
});
await finish();
