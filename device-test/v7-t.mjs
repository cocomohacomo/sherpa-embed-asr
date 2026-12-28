// 文字起こしの停止と再開を、止める時機を変えて繰り返す (PR 174)。間が抜けない・二重にならないこと
import { copyFileSync } from "node:fs";
import { commit, vol, A, META, WD, asrRunning, btn, check, click, finish, importWav, join, launch, notices, readDoc, recognize, saved, segs, sleep, step, until } from "./v7-lib.mjs";
const N = Number(process.env.TIMES ?? 16);
await step("STOP", async (r) => {
  await launch(); r.runs = []; const miss = (d) => META.turns.filter((t) => !d.segs.some((s) => s.start < t.end - 0.5 && s.end > t.start + 0.5)).map((t) => t.start);
  for (let i = 0; i < N; i++) {
    const wav = join(WD, `s${i}.wav`), doc = wav.replace(/wav$/, "vdoc"); copyFileSync(join(A, "conv.wav"), wav); if (i) { await click("ホーム"); await sleep(600); } await importWav(wav, doc); await click("文字起こし（");
    const want = 1 + (i % 8) * 2; await until(async () => (await segs()).length >= want, 300000, want + " 件", 30); await sleep((i * 130) % 900); const x = { want, running: await asrRunning() }; r.runs.push(x);
    if (x.running) { await click("文字起こしを停止"); await until(async () => !(await asrRunning()), 60000, "停止"); await sleep(800); x.atStop = (await segs()).length; await saved(); const h = readDoc(doc).segs; x.stopEnd = h.at(-1)?.end; x.heldGap = Math.max(0, ...h.map((s, k) => (k ? s.start - h[k - 1].end : 0))); if (await btn("続きから文字起こし")) await recognize(600000, "続きから文字起こし"); else x.noResume = true; }
    await saved(); const d = readDoc(doc); x.n = d.segs.length; x.miss = miss(d); x.gap = +Math.max(0, ...d.segs.map((s, k) => (k ? s.start - d.segs[k - 1].end : 0))).toFixed(2); x.lap = d.segs.some((s, k) => k && s.start < d.segs[k - 1].end - 0.001); x.end = d.segs.at(-1).end;
  }
  r.notices = await notices(); check({ "途中で止めた回が 8 回以上": r.runs.filter((x) => x.running).length >= 8, "どの回も発話が抜けない": r.runs.every((x) => !x.miss.length), "3 秒を超える空きがない": r.runs.every((x) => x.gap < 3), "二重にならない": r.runs.every((x) => !x.lap) });
});
// 止めた直後に、保存を挟まずに続きから始める。r36 で 4 発話が抜けたときと同じ順序
await step("QUICK", async (r) => {
  await launch(); r.runs = []; const miss = (d) => META.turns.filter((t) => !d.segs.some((s) => s.start < t.end - 0.5 && s.end > t.start + 0.5)).map((t) => t.start);
  for (let i = 0; i < N; i++) {
    const wav = join(WD, `q${i}.wav`), doc = wav.replace(/wav$/, "vdoc"); copyFileSync(join(A, "conv.wav"), wav); if (i) { await click("ホーム"); await sleep(600); } await importWav(wav, doc); await click("文字起こし（");
    await until(async () => (await segs()).length >= 4, 300000, "4 件", 60); await sleep((i * 70) % 500); const x = { running: await asrRunning() }; r.runs.push(x);
    if (x.running) { await click("文字起こしを停止"); await until(async () => !(await asrRunning()), 60000, "停止"); await sleep(i % 2 ? 100 : 800); x.stop = (await segs()).slice(-2).map((s) => s.text.slice(0, 12)); x.atStop = (await segs()).length; await recognize(600000, "続きから文字起こし"); }
    await saved(); const d = readDoc(doc); x.n = d.segs.length; x.miss = miss(d); x.gap = +Math.max(0, ...d.segs.map((s, k) => (k ? s.start - d.segs[k - 1].end : 0))).toFixed(2); x.lap = d.segs.some((s, k) => k && s.start < d.segs[k - 1].end - 0.001); x.end = d.segs.at(-1).end;
  }
  r.notices = await notices(); check({ "途中で止めた回が 8 回以上": r.runs.filter((x) => x.running).length >= 8, "どの回も発話が抜けない": r.runs.every((x) => !x.miss.length), "3 秒を超える空きがない": r.runs.every((x) => x.gap < 3), "二重にならない": r.runs.every((x) => !x.lap) });
});
await finish();
