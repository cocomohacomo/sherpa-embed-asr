// 強制終了と復旧 (R-02・R-03・K-01・K-02・K-04・K-05・K-08)、終了確認の残り (WIN-DEVICE-04)
import { commit, vol, A, META, DATA, WD, attach, basename, btn, check, click, close, editSeg, ev, exited, existsSync, finish, has, hasnt, importWav, join, kill, launch, logLines, mem, notice, notices, opened, path, play, readDoc, ready, recognize, record, recoveries, recovery, res, saveState, saved, say, seen, segs, shot, sleep, stateIs, step, stopPlay, text, until, walk, windows, wmClose, asrRunning } from "./v7-lib.mjs";
const W = (n) => join(WD, n), CONV = join(A, "conv.wav"), QUIET = join(A, "quiet.wav"), norm = (t) => (t ?? "").replace(/\s+/g, "");
const locks = () => walk(WD).filter((f) => f.endsWith(".lock")).map((f) => basename(f));
const dialog = () => ev("[...document.querySelectorAll('[role=dialog],[role=alertdialog]')].map(e=>e.innerText.replace(/\\n+/g,' | ')).pop()??null");
const recTime = () => ev("(document.body.innerText.match(/\\d\\d:\\d\\d:\\d\\d(\\.\\d+)?/g)||[]).slice(0,4)");
async function closeDialog() { wmClose(); await has("アプリを終了しますか", 20000); await sleep(300); return dialog(); }

// 録音を止めた直後の強制終了
for (const [k, wait] of [["R03a", 0], ["R03b", 1], ["R03c", 2]]) await step(k, async (r) => {
  await launch(); play(QUIET); await sleep(1500); const t0 = await record(); await sleep(20000); r.live = (await segs()).length; r.clock = await recTime();
  const t1 = await click("録音を止める"); if (wait) await until(async () => !(await btn("録音を止める")), 20000, "録音の停止", 10); if (wait === 2) await sleep(1000);
  r.killAfterMs = (await kill()) - t1; stopPlay(); const sec = (t1 - t0) / 1000; r.recSec = +sec.toFixed(2);
  await launch(); await sleep(2500); r.list = await recoveries(); await shot(k + "-list"); check({ 復旧の一覧に出る: r.list.length > 0 }); if (!r.list.length) { r.screen = await text(); return; }
  const jrn = r.list.map((x) => (x.match(/recording-\d+\.jrn/) ?? [])[0]).filter(Boolean).sort().pop(); await recovery(jrn, "復旧して開く"); await until(() => btn("録音を始める") || btn("新しい文書で録音を始める"), 60000, "復旧した文書"); await sleep(2500); r.notices = await notices(); r.saveState = await saveState();
  await click("保存（"); const doc = W(k + ".vdoc"); if (await until(() => ev("!!document.querySelector('[role=dialog] input')"), 6000, "保存先").catch(() => 0)) await path(doc); await stateIs("保存済み"); await sleep(500);
  const d = readDoc(doc); r.audioSec = d.audioSec; r.segs = d.segs.length; r.gap = +(sec - d.audioSec).toFixed(2); r.left = await recoveries(); check({ 停止までの音声が残る: d.audioSec > sec - 1.0 && d.audioSec < sec + 2 });
});

// 編集の復旧: 戻す途中の強制終了、占有印、削除
await step("K", async (r) => {
  const mine = "\\k.vdoc", has1 = (l) => l.some((x) => x.includes(mine)); const doc = W("k.vdoc"); await launch(); await importWav(CONV, doc); r.recognizeSec = await recognize(600000); await saved(); const base = readDoc(doc);
  await editSeg(0, "【編集一】"); await saved(); await kill(); // K-04: 保存直後
  const d4 = readDoc(doc); r.k04 = { text0: d4.segs[0].text }; r.lock = locks(); check({ "K-04 保存した内容が残る": d4.segs[0].text.endsWith("【編集一】") && d4.segs.length === base.segs.length, "K-08 占有印が残る状態を作れた": r.lock.length > 0 });
  await launch(doc); await opened(doc); r.k08 = { screen: (await text()).slice(0, 500), save: await saveState() }; check({ "K-08 そのまま編集で開ける": !(await seen("読み取り専用")) && (await segs())[0].text.includes("【編集一】") });
  await editSeg(1, "【編集二】"); await sleep(12000); await kill(); // K-01
  await launch(); await sleep(2500); r.list1 = await recoveries(); await shot("k-list"); check({ "K-01 一覧に出る": has1(r.list1) });
  const t = await recovery(mine, "編集を戻す"); r.k02KillMs = (await kill()) - t; // K-02: 戻す途中
  await launch(); await sleep(2500); r.list2 = await recoveries(); check({ "K-02 もう一度出る": has1(r.list2) });
  await recovery(mine, "編集を戻す"); await until(async () => (await segs()).length > 0, 60000, "戻した本文"); await sleep(1000); const s = await segs(); r.back = { n: s.length, s1: s[1]?.text, save: await saveState() }; await shot("k-restored");
  check({ "K-02 やり直して編集が戻る": s[1]?.text.includes("【編集二】") && s.length === base.segs.length, "K-02 未保存になる": r.back.save === "未保存" });
  await kill(); await launch(); await sleep(2500); r.list3 = await recoveries(); check({ "K-05 前提: 一覧に出る": has1(r.list3) });
  r.mine = 0; while (has1(await recoveries()) && r.mine < 5) { await recovery(mine, "削除"); await has("元に戻せません", 8000); await click("削除する"); await sleep(1200); r.mine++; }
  r.after = await recoveries(); await kill(); await launch(); await sleep(3000); r.list4 = await recoveries(); check({ "K-05 削除後は出ない": !has1(r.after) && !has1(r.list4) && r.after.length === r.list3.length - r.mine });
  const d = readDoc(doc); check({ "K-05 文書は変わらない": d.segs[1].text === base.segs[1].text && d.segs[0].text.endsWith("【編集一】") });
});

// 認識の復旧の途中の強制終了、その後の続きと音声の末尾
for (const [k, delay] of [["R02a", 0], ["R02b", 60], ["R02c", 250]]) await step(k, async (r) => {
  const doc = W(k + ".vdoc"); await launch(); await importWav(CONV, doc); await click("文字起こし（"); const got = await until(async () => { const s = await segs(); return s.length >= 3 ? s : null; }, 300000, "3 件", 60);
  r.running = await asrRunning(); await kill(); r.seen = got.map((x) => x.text);
  await launch(doc); await opened(doc); await ready("復旧する", 30000); await click("復旧する"); await ready("復旧を開始", 10000); const t = await click("復旧を開始"); if (delay) await sleep(delay); r.killMs = (await kill()) - t;
  r.docAfterKill = readDoc(doc).segs.length; await launch(doc); await opened(doc); await sleep(4000); const b = await btn("復旧する"); r.band = !!b; r.edits = await recoveries(); r.n1 = (await segs()).length; await shot(k + "-again");
  if (b) { await click("復旧する"); await ready("復旧を開始", 10000); await click("復旧を開始"); const n = await notice(/^asrRecovery(Completed|Failed)$/, 120000); r.result = n; check({ もう一度復旧できる: n.code === "asrRecoveryCompleted" }); } else check({ もう一度復旧できるか復旧済み: r.n1 >= got.length });
  await saved(); const d = readDoc(doc); r.docSegs = d.segs.map((s) => [s.start, s.end, s.text]);
  check({ 見えていた本文が戻る: got.every((x) => d.segs.some((s) => norm(s.text) === norm(x.text))), 二重にならない: d.segs.every((s, i) => !i || s.start >= d.segs[i - 1].end - 0.001) && new Set(d.segs.map((s) => s.id)).size === d.segs.length });
  if (k !== "R02a") return; // 続きから最後まで (ASR-DEVICE-03 の復旧後)
  if (!(await btn("続きから文字起こし"))) { r.noResume = await btn("文字起こし"); check({ 続きから文字起こしが出る: false }); return; }
  await recognize(600000, "続きから文字起こし"); await saved(); const e = readDoc(doc), last = META.turns.at(-1); r.final = e.segs.map((s) => [s.start, s.end, s.speaker, s.text]);
  check({ "ASR-03 復旧して続けても末尾まで文字が出る": e.segs.at(-1).end > last.end - 1.5, "ASR-03 続きの時刻が合う": META.turns.every((t) => e.segs.some((x) => Math.abs(x.start - t.start) < 1.2)), "ASR-03 続きも二重なし": e.segs.every((s, i) => !i || s.start >= e.segs[i - 1].end - 0.001) });
});

// 終了確認
await step("W1", async (r) => { // 録音中の ×: キャンセル → 保存して終了 (保存先なし)
  const doc = W("w1.vdoc"); await launch(); play(QUIET); await sleep(1000); const t0 = await record(); await sleep(8000);
  r.dialog = await closeDialog(); await shot("w1"); check({ 録音中の理由が出る: r.dialog.includes("録音中"), 保存して終了が選べる: r.dialog.includes("保存して終了") });
  await click("キャンセル"); await sleep(1500); check({ キャンセルで録音が続く: !!(await btn("録音を止める")) }); await sleep(3000);
  await closeDialog(); await click("保存して終了"); await until(() => ev("!!document.querySelector('[role=dialog] input')"), 30000, "保存先の入力欄"); const t1 = Date.now(); await shot("w1-path");
  await ev("[...document.querySelectorAll('[role=dialog]')].filter(d=>d.querySelector('input')).pop().querySelectorAll('button').forEach(b=>{if(b.innerText.trim()==='キャンセル')b.click()})"); await sleep(1000); r.afterCancel = await dialog(); check({ 保存先をやめると終了しない: !!r.afterCancel?.includes("アプリを終了しますか") }); // 確認へ戻る
  await click("保存して終了"); await path(doc); check({ 保存が終わって閉じる: await exited(60000) }); r.recSec = (t1 - t0) / 1000;
  const d = readDoc(doc); r.audioSec = d.audioSec; r.segs = d.segs.length; check({ 録音が文書に残る: d.audioSec > 11 && d.audioSec < r.recSec + 3 });
  await launch(); await sleep(2500); r.list = await recoveries(); check({ 次の起動で復旧の案内が出ない: !r.list.some((x) => x.includes("\\w1.vdoc")) });
});
await step("W2", async (r) => { // 録音中の × → 保存せずに終了
  await launch(); play(QUIET); await sleep(1000); await record(); await sleep(8000); await closeDialog(); await click("保存せずに終了"); check({ 閉じる: await exited(30000) }); r.log = logLines().slice(-4); check({ 後片付けの記録が残る: r.log.some((l) => l.includes("終了: コアを止めています")) });
  await launch(); await sleep(2500); r.list = await recoveries(); r.note = "保存せずに終了した録音が次の起動で一覧に出るか (仕様の確認用)"; await shot("w2-next");
});
await step("W3", async (r) => { // 未保存の新規 → 保存して終了 (保存先なし、録音は止めた後)
  const doc = W("w3.vdoc"); await launch(); play(QUIET); await sleep(1000); await record(); await sleep(10000); await click("録音を止める"); await until(async () => !(await btn("録音を止める")), 30000, "停止"); stopPlay(); await sleep(3000); r.save = await saveState();
  r.dialog = await closeDialog(); check({ 未保存の理由が出る: r.dialog.includes("保存していない変更") }); await click("保存して終了"); await path(doc); check({ 保存して閉じる: await exited(60000), 文書を読める: readDoc(doc).audioSec > 8 });
});
await step("W4", async (r) => { // ミニウィンドウを開いたままの ×
  await launch(); await sleep(1500); await click("新規作成"); await ready("録音のミニウィンドウを開く", 20000); await click("録音のミニウィンドウを開く"); await sleep(4000); r.windows = windows(); check({ ミニウィンドウが開いた: r.windows.includes("録音 —") });
  wmClose(); const ok = await exited(8000); if (!ok) { r.dialog = await dialog(); if (r.dialog?.includes("アプリを終了しますか")) { await click(r.dialog.includes("保存せずに終了") ? "保存せずに終了" : "終了する"); } }
  check({ ミニも閉じてアプリが終わる: ok || (await exited(20000)) });
});
await step("W4rec", async (r) => { // ミニウィンドウを開いて録音中の × → 保存して終了
  const doc = W("w4.vdoc"); await launch(); play(QUIET); await sleep(1000); await record(); await click("録音のミニウィンドウを開く"); await sleep(8000); r.windows = windows(); check({ ミニウィンドウが開いた: r.windows.includes("録音 —") });
  await closeDialog(); await click("保存して終了"); await path(doc); check({ ミニも閉じて終わる: await exited(60000), 録音が残る: readDoc(doc).audioSec > 7 }); const d = readDoc(doc); r.segs = d.segs.map((x) => [x.start, x.end, x.text]); await launch(); await sleep(2500); r.list = await recoveries(); r.lost = JSON.stringify(r).includes("秒分の音声を認識に渡せません"); check({ 最後の文字起こしが文書に入る: d.segs.length > 0 && d.segs.at(-1).end > 6, 次の起動で復旧の案内が出ない: !r.list.some((x) => x.includes("\\w4.vdoc")) }); await close();
});
await finish();
