// 3 時間 15 分の音声の文字起こし (L-02) のやり直し。r11-l が書き出した WAV を使い、画面側のメモリの内訳も測る
import { A, DATA, META, WD, asrRunning, btn, check, click, close, editSeg, ev, finish, send, join, key, launch, mem, notices, opened, path, play, ps, readDoc, record, recoveries, saveState, saved, say, seen, segs, shot, sleep, stateIs, statSync, step, stopPlay, until, walk } from "./v7lib.mjs";
const GB = (n) => +(n / 1073741824).toFixed(3), MB = (n) => Math.round(n / 1048576);
const web = async () => { await send("Performance.enable"); const m = Object.fromEntries((await send("Performance.getMetrics")).metrics.map((x) => [x.name, x.value])); return { jsUsedMB: MB(m.JSHeapUsedSize), jsTotalMB: MB(m.JSHeapTotalSize), nodes: m.Nodes, listeners: m.JSEventListeners }; };
await step("ASR", async (r) => {
  const wav = process.env.WAV ?? join(WD, "..", "r11-l", "long-asr.wav"), doc = join(WD, "long-asr.vdoc"); r.wavGB = GB(statSync(wav).size);
  await launch(); await sleep(1500); await click("音声を選ぶ"); await path(wav); await until(() => seen("デコード確認済み"), 1800000, "検査"); await click("別の保存先を選ぶ"); await path(doc); await until(() => ev(`[...document.querySelectorAll('dd')].some(e=>e.innerText.trim()===${JSON.stringify(doc)})`), 8000, "保存先の表示"); await click("取り込んで編集を始める"); await until(() => btn("文字起こし（"), 1800000, "取り込み"); await stateIs("保存済み", 1800000); await click("文字起こし（"); await until(asrRunning, 60000, "開始"); const t0 = Date.now(); r.mem = [];
  const m1 = async (k) => { const x = [k, mem(), await web(), (await segs()).length]; r.mem.push(x); say("計測", x); };
  for (let k = 0; await asrRunning(); k++) { if (Date.now() - t0 > 3 * 3600e3) throw new Error("3 時間で終わらない"); if (k % 10 === 0) await m1(Math.round((Date.now() - t0) / 1000)); await sleep(30000); }
  r.sec = Math.round((Date.now() - t0) / 1000); await m1("終了"); await send("HeapProfiler.collectGarbage"); await sleep(3000); await m1("GC 後");
  const t1 = Date.now(); if ((await saveState()) === "未保存") await click("保存（"); await stateIs("保存済み", 1800000); r.saveSec = Math.round((Date.now() - t1) / 1000); await m1("保存後");
  const d = readDoc(doc); r.n = d.segs.length; r.audioSec = d.audioSec; r.last = d.segs.at(-1); const cover = new Set(d.segs.map((s) => Math.floor(s.start / 60))); r.emptyMinutes = Array.from({ length: Math.floor(d.audioSec / 60) }, (_, i) => i).filter((i) => !cover.has(i)); check({ "3 時間超を最後まで文字起こし": r.last.end > d.audioSec - 20, "文字の無い 1 分が無い": r.emptyMinutes.length === 0, "開始の順に並ぶ": d.segs.every((s, i) => !i || s.start >= d.segs[i - 1].start) }); r.lapped = d.segs.filter((s, i) => i && s.start < d.segs[i - 1].end - 0.001).length;
});
await step("RESAVE", async (r) => { // 4 GB を超える文書を開き直し、編集して続けて 2 回保存する
  const doc = join(WD, "long-asr.vdoc"), before = readDoc(doc); await launch(doc); await opened(doc, 900000); r.n = (await segs()).length; r.saveSec = [];
  for (const add of ["あ", "い"]) { await editSeg(0, add); const t = Date.now(); await click("保存（"); await sleep(2000); await stateIs("保存済み", 1800000); r.saveSec.push(Math.round((Date.now() - t) / 1000)); }
  const d = readDoc(doc); r.notices = await notices(); r.first = d.segs[0].text; r.revisions = Object.values(d.json ?? {}).find((x) => x?.revisions)?.revisions?.length ?? null;
  check({ "開き直しても全発話がある": r.n === before.segs.length, "編集が 2 回とも保存される": d.segs[0].text.endsWith("あい"), "ほかの発話は変わらない": d.segs.length === before.segs.length && d.segs.slice(1).every((x, i) => x.text === before.segs[i + 1].text) });
});
await finish();
