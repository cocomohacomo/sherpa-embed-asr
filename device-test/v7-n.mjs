// 共有フォルダー (SMB) に置いた文書・音声・動画・アプリでの確認 (PR 177)。Windows が元から持つ管理共有を通して、この作業フォルダーだけを使う
// 文書だけ共有: node v7n.mjs <zip> <回>      アプリごと共有: node \\127.0.0.1\D$\...\v7n.mjs <zip> <回> APP
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, readFileSync } from "node:fs";
import { commit, vol, A, DATA, EXE, META, R, WD, asrRunning, btn, check, click, close, editSeg, finish, has, importWav, join, kill, launch, notice, notices, opened, path, readDoc, recognize, saved, segs, seen, shot, sleep, stateIs, step, until, walk } from "./v7-lib.mjs";
if (process.argv[4] === "APPSHARE" && process.argv[3] === "r82b-n") { const { spawnSync: run } = await import("node:child_process"); run(process.execPath, ["v7-u.mjs", process.argv[2], "r82b-u2", "REPL"], { windowsHide: true, stdio: "ignore" }); await new Promise((r) => setTimeout(r, 5000)); run(process.execPath, ["v7-b.mjs", process.argv[2], "r82b-b", "ASR03,ED03,ED04,VP"], { windowsHide: true, stdio: "ignore" }); await new Promise((r) => setTimeout(r, 5000)); }
const unc = (p) => (p.startsWith("\\\\") ? p : "\\\\127.0.0.1\\" + p[0] + "$" + p.slice(2)), SD = unc(WD), W = (n) => join(SD, n), norm = (t) => (t ?? "").replace(/\s+/g, "");
const miss = (d) => META.turns.filter((t) => !d.segs.some((s) => s.start < t.end - 0.5 && s.end > t.start + 0.5)).map((t) => t.start);
const put = (from, name) => { copyFileSync(from, W(name)); return W(name); };
const video = [join(A, "v7video.mp4"), join(R, "v7video.mp4")].find((f) => existsSync(f));
// 取り込み → 文字起こし → 編集して保存 → 開き直す
const flow = async (r, wav, name) => {
  const doc = W(name + ".vdoc"); await launch(); await importWav(wav, doc); r.sec = await recognize(600000).catch(async (e) => { r.why = await notices(); await shot("start-" + name); throw e; }); await saved(); r.notices = await notices();
  const d = readDoc(doc); r.n = d.segs.length; r.miss = miss(d); check({ "文字起こしが始まり終わる": d.segs.length > 0, "発話が抜けない": !r.miss.length, "話者も分かれる": new Set(d.segs.map((x) => x.speaker).filter(Boolean)).size >= 2, "認識や保存の失敗の知らせが無い": !r.notices.some((x) => /asr.*(Fail|NotSaved)|save.*Fail/i.test(x.code)) });
  await editSeg(0, "【共有】"); await click("保存（"); await stateIs("保存済み"); r.closed1 = await close(); await launch(doc); await opened(doc); const s = await segs(); check({ "開き直すと編集も全発話も残る": s.length === d.segs.length && s[0].text.includes("【共有】"), "読み取り専用にならない": !(await seen("読み取り専用")) });
};
if (process.argv[4] !== "APP") {
  await step("WAV", (r) => flow(r, put(join(A, "conv.wav"), "会議 1.wav"), "会議 1"));
  await step("VIDEO", async (r) => { if (!video) throw new Error("動画が無い"); const v = put(video, "動画.mp4"), doc = W("動画.vdoc"); await launch(); await click("動画を選ぶ"); await path(v); await has("デコード確認済み", 180000); await click("取り込んで編集を始める"); await until(async () => (await seen("動画.vdoc")) && (await btn("文字起こし（")), 180000, "取り込み"); await stateIs("保存済み", 180000); await sleep(500); r.sec = await recognize(600000).catch(async (e) => { r.why = await notices(); throw e; }); await saved(); r.n = readDoc(doc).segs.length; check({ "動画も文字起こしできる": r.n > 0 }); });
  await step("STOP", async (r) => { // 停止と続き
    await launch(); r.runs = [];
    for (let i = 0; i < 4; i++) {
      const wav = put(join(A, "conv.wav"), `停止${i}.wav`), doc = wav.replace(/wav$/, "vdoc"); if (i) { await click("ホーム"); await sleep(600); } await importWav(wav, doc); await click("文字起こし（");
      await until(async () => (await segs()).length >= 3 + i * 2, 300000, "途中まで", 60); const x = { running: await asrRunning() }; r.runs.push(x);
      if (x.running) { await click("文字起こしを停止"); await until(async () => !(await asrRunning()), 60000, "停止"); await sleep(i % 2 ? 100 : 800); await recognize(600000, "続きから文字起こし"); }
      await saved(); const d = readDoc(doc); x.n = d.segs.length; x.miss = miss(d); x.lap = d.segs.some((s, k) => k && s.start < d.segs[k - 1].end - 0.001);
    }
    check({ "途中で止めた": r.runs.filter((x) => x.running).length >= 3, "抜けない": r.runs.every((x) => !x.miss.length), "二重にならない": r.runs.every((x) => !x.lap) });
  });
  await step("KILL", async (r) => { // 認識の途中の強制終了と復旧、その続き
    const wav = put(join(A, "conv.wav"), "復旧.wav"), doc = W("復旧.vdoc"); await launch(); await importWav(wav, doc); await click("文字起こし（"); const got = await until(async () => { const s = await segs(); return s.length >= 3 ? s : null; }, 300000, "3 件", 60); r.running = await asrRunning(); await kill();
    await launch(doc); await opened(doc); await click("復旧する", 30000); await click("復旧を開始"); r.result = await notice(/^asrRecovery(Completed|Failed)$/, 120000); check({ "強制終了のとき認識中": r.running, "復旧できる": r.result.code === "asrRecoveryCompleted" });
    await saved(); const d = readDoc(doc); check({ "見えていた本文が戻る": got.every((x) => d.segs.some((s) => norm(s.text) === norm(x.text))) }); await recognize(600000, "続きから文字起こし"); await saved(); const e = readDoc(doc); r.n = e.segs.length; r.miss = miss(e); check({ "続けて最後まで": !r.miss.length, "二重にならない": e.segs.every((s, i) => !i || s.start >= e.segs[i - 1].end - 0.001) });
  });
  await step("APPSHARE", async (r) => { // アプリごと共有から動かす: 台本を共有のパスから動かし直す
    const [zip, tag] = process.argv.slice(2), c = spawnSync(process.execPath, [unc(join(R, "v7-n.mjs")), zip, tag + "-app", "APP"], { cwd: R, encoding: "utf8", windowsHide: true, timeout: 15 * 60000 }); r.status = c.status; r.err = c.stderr?.slice(-500);
    const j = JSON.parse(readFileSync(join(R, "logs", tag + "-app.json"), "utf8")); r.app = j.steps.APP; r.checks = j.checks.APP; check({ "共有に置いたアプリで通しで使える": c.status === 0 && j.steps.APP?.ok === true });
  });
} else await step("APP", async (r) => { r.exe = EXE; check({ "アプリも共有から動かす": EXE.startsWith("\\\\") }); await flow(r, put(join(A, "conv.wav"), "会議.wav"), "会議"); r.data = walk(DATA).length; });
await finish();
