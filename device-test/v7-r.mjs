// 起動の作り替え (PR 172) と設定替えのメモリ (PR 173) まわりの追加確認
// START 起動の繰り返し、OPEN 起動中・起動後の 2 つ目の起動、EARLY 起動直後の操作、LOCK 前の版が残したロック、LONG 長い文書の編集
// 使い方: node v7r.mjs <新しい版の zip フォルダー> <回の名前> [試験名,..]。前の版は環境変数 OLDZIP (既定 zip-v19)
import { spawn, spawnSync } from "node:child_process";
import { copyFileSync, readFileSync, writeFileSync } from "node:fs";
import { commit, vol, A, EXE, R, WD, btn, check, click, editSeg, ev, existsSync, finish, has, importWav, join, jsel, key, kill, launch, logLines, notices, opened, path, pid, play, ps, readDoc, recognize, record, recoveries, saveState, saved, seen, segs, shot, sleep, stateIs, step, stopPlay, text, type, until, asrRunning, windows } from "./v7-lib.mjs";
const W = (n) => join(WD, n), [ZIP, TAG] = process.argv.slice(2), OLD = process.env.OLDZIP ?? "zip-v19", S = JSON.stringify, CONV = join(A, "conv.wav");
const texts = async () => (await segs()).map((s) => s.text), same = (a, b) => S(a) === S(b);
const count = () => Number(ps("@(Get-Process desktop-asr -EA 0).Count"));
const front = () => ps(`Add-Type -Name F -Namespace N -MemberDefinition '[DllImport("user32.dll")]public static extern IntPtr GetForegroundWindow();[DllImport("user32.dll")]public static extern uint GetWindowThreadProcessId(IntPtr h,out uint p);';$p=0;[void][N.F]::GetWindowThreadProcessId([N.F]::GetForegroundWindow(),[ref]$p);$p-eq${pid()}`) === "True";
const one = (w) => (w.match(/\[[^\]]+\]/g) ?? []).filter((x) => x.includes("VDoc Studio")).length === 1 && !w.includes("起動しています");
const engineMarks = () => logLines().filter((x) => x.includes("起動の時間: 音声認識の準備")).length;
// 2 つ目の起動 (エクスプローラーで開いたときと同じく引数で渡す)。すぐ終わるはずなので、残ったら自分が起動したものだけ止める
const second = (...args) => new Promise((ok) => { const t = Date.now(), c = spawn(EXE, args, { stdio: "ignore", env: { ...process.env, DESKTOP_ASR_PATH_PROMPT: "1" } }), k = setTimeout(() => { c.kill(); ok({ stayed: true }); }, 20000); c.on("exit", (code) => { clearTimeout(k); ok({ stayed: false, code, ms: Date.now() - t }); }); });
const base = async () => { const d = W("base.vdoc"); if (!existsSync(d)) { await launch(); await importWav(CONV, d); await recognize(600000); await saved(); await kill(); } return d; };

if (process.argv[4] === "OLDKILL") { // 前の版で文書を開いたまま強制終了し、ロックを残す
  await step("OLDKILL", async (r) => { const doc = W("lock.vdoc"); await launch(); await importWav(CONV, doc); await recognize(600000); await saved(); r.lock = JSON.parse(readFileSync(doc + ".lock", "utf8")); await kill(); check({ "ロックが残る": existsSync(doc + ".lock"), "開始の印が入っている": !!r.lock.processStart }); });
  await finish();
}
await step("START", async (r) => {
  r.runs = []; for (let i = 0; i < 6; i++) { await launch(); await sleep(800); const w = windows(), f = front(), n = count(); await has("新規プロジェクト", 10000); const v = await ev("document.visibilityState"); r.runs.push({ w, f, n, v }); if (!i) await shot("start"); await kill(); }
  check({ "窓は主の画面 1 つだけ": r.runs.every((x) => one(x.w)), "主の画面が前面": r.runs.every((x) => x.f), "プロセスは 1 つ": r.runs.every((x) => x.n === 1), "画面が見えている": r.runs.every((x) => x.v === "visible") });
});
await step("OPEN", async (r) => {
  const b = await base(), docs = ["開く1", "開く2", "開く3"].map((n) => W(n + ".vdoc")); docs.forEach((d) => copyFileSync(b, d)); const n0 = readDoc(b).segs.length;
  const early = async (first, args, wait) => { const old = pid(), p = launch(...first); p.catch(() => 0); for (let i = 0; i < 2000 && pid() === old; i++) await sleep(5); await sleep(wait); const s = await second(...args); await p; return s; };
  const now = async (doc) => { await opened(doc, 60000); await sleep(1500); return { w: windows(), f: front(), n: count(), segs: (await segs()).length, ro: await seen("読み取り専用"), notices: await notices() }; }, ok = (x) => one(x.w) && x.n === 1 && x.segs === n0 && !x.ro;
  await launch(docs[0]); r.arg = await now(docs[0]); check({ "文書を渡して起動すると開く": ok(r.arg) }); r.s1 = await second(docs[1]); r.second = await now(docs[1]); check({ "動いているときは同じ画面で開く": ok(r.second) && !r.s1.stayed, "開いたら前面に出る": r.second.f }); await kill();
  r.early = []; for (const wait of [150, 500, 1000]) { const s = await early([], [docs[2]], wait); r.early.push({ wait, s, ...(await now(docs[2])) }); await shot("early-" + wait); await kill(); } check({ "起動中に渡しても画面 1 つで開く": r.early.every((x) => ok(x) && !x.s.stayed) });
  const s = await early([docs[0]], [], 400); r.plain = { s, ...(await now(docs[0])) }; check({ "起動中にもう一度起動しても文書が開いたまま": ok(r.plain) && !s.stayed }); await kill();
});
await step("EARLY", async (r) => { // 音声認識の準備が済む前の操作
  const b = await base(), doc = W("early.vdoc"); copyFileSync(b, doc); let m = engineMarks(); await launch(); r.status = (await text()).match(/音声認識を準備しています[^|]*/)?.[0] ?? null; await click(".vdoc ファイルを開く"); await path(doc); await until(async () => (await segs()).length > 0, 60000, "本文"); r.openBeforeReady = engineMarks() === m; await editSeg(0, "【早い編集】"); r.editBeforeReady = engineMarks() === m; await saved(); check({ "準備中に文書を開いて直せる": readDoc(doc).segs[0].text.endsWith("【早い編集】"), "準備が済む前に開いた": r.openBeforeReady }); await kill();
  m = engineMarks(); await launch(); play(CONV); const b1 = await until(async () => { const x = await btn("PC の音"); return x && !x.disabled ? x : null; }, 40000, "PC の音"); if (b1.checked !== "true") await click("PC の音"); await click("録音を開始"); await until(() => btn("録音を止める"), 30000, "録音の開始", 30); const t0 = Date.now(); r.recBeforeReady = engineMarks() === m; await shot("early-rec");
  await sleep(40000); const t1 = await click("録音を止める"); await until(async () => !(await btn("録音を止める")), 60000, "停止"); stopPlay(); await until(async () => !(await asrRunning()) && (await seen("認識停止")), 300000, "残りの認識"); await sleep(3000); r.live = (await segs()).length; r.notices = await notices(); const out = W("early-rec.vdoc"); await click("保存（"); await path(out); await stateIs("保存済み", 60000); await sleep(500);
  const d = readDoc(out); r.recSec = (t1 - t0) / 1000; r.audioSec = d.audioSec; r.first = d.segs[0]; r.n = d.segs.length; check({ "準備中に録音を始められる": r.recBeforeReady, "音声が全部残る": Math.abs(d.audioSec - r.recSec) < 2, "最初の 10 秒から文字がある": d.segs.length > 0 && d.segs[0].start < 10 });
});
await step("LOCK", async (r) => {
  const c = spawnSync(process.execPath, ["v7r.mjs", OLD, TAG + "-old", "OLDKILL"], { cwd: R, windowsHide: true, timeout: 20 * 60000 }), src = join(R, "work", TAG + "-old", "lock.vdoc"); r.old = c.status; const lock = JSON.parse(readFileSync(src + ".lock", "utf8")); r.lockKeys = Object.keys(lock);
  await launch(src); await opened(src); r.readOnly = await seen("読み取り専用"); await editSeg(0, "【新しい版】"); await saved(); check({ "前の版が残したロックを取り直して編集できる": !r.readOnly && readDoc(src).segs[0].text.endsWith("【新しい版】") }); await kill();
  // 生きているほかのプロセス (この台本自身) が持つロックは奪わない。前の版と新しい版は同時に起動できないので、その代わり
  const live = W("live.vdoc"); copyFileSync(src, live); const start = ps(`(Get-Process -Id ${process.pid}).StartTime.ToUniversalTime().Ticks`), own = S({ ...lock, pid: process.pid, processStart: start }); writeFileSync(live + ".lock", own); r.start = [start, lock.processStart]; await launch(live); await opened(live).catch(() => 0); await sleep(1500); r.live = { ro: await seen("読み取り専用"), notices: await notices(), screen: (await text()).slice(0, 400) }; await shot("lock-live"); check({ "動いているプロセスのロックは奪わず読み取り専用": r.live.ro && readFileSync(live + ".lock", "utf8") === own }); await kill();
  // 同じ番号でも開始時刻が違えば、終わったプロセスの残りとして取り直す
  const re = W("reused.vdoc"); copyFileSync(src, re); writeFileSync(re + ".lock", S({ ...lock, pid: process.pid, processStart: String(BigInt(start) - 36000000000n) })); await launch(re); await opened(re); r.reused = await seen("読み取り専用"); check({ "番号だけ同じ古いロックは取り直す": !r.reused });
});
await step("LONG", async (r) => { // 100 件以上の発話がある文書
  const src = [join(R, "work", TAG.replace(/^r\d+-.*$/, "r36-c"), "hour.vdoc"), join(R, "work", "r30-c", "hour.vdoc"), join(R, "work", "r14-c", "hour.vdoc")].find(existsSync), doc = W("hour.vdoc"); copyFileSync(src, doc); r.src = src; await launch(doc); await opened(doc); const t0 = await texts(), n = t0.length, i = Math.floor(n / 2); r.n = n; check({ "100 件以上": n >= 100 });
  // キャレットは発話の中の位置で決める。Home・End は表示上の行で動き、折り返しや前後の発話に入るため使わない
const caret = async (k, at) => { await jsel(`(()=>{const e=document.querySelectorAll('[data-segment]')[${k}];e.scrollIntoView({block:'center'});const q=[...e.getClientRects()].filter(x=>x.width>8)[0];return {disabled:false,scrollIntoView(){},getBoundingClientRect:()=>({x:q.x,y:q.y,width:q.width/2,height:q.height})}})()`); await sleep(300);
  const now = await ev(`(()=>{const e=document.querySelectorAll('[data-segment]')[${k}],w=document.createTreeWalker(e,NodeFilter.SHOW_TEXT),t=[];for(let n;n=w.nextNode();)if(n.length&&!n.parentElement.closest('[data-nontext],button'))t.push(n);let o=${at === "Home" ? 0 : at === "End" ? "Infinity" : at};for(const [i,n] of t.entries()){if(o<=n.length||i===t.length-1){getSelection().collapse(n,Math.min(o,n.length));break}o-=n.length}const f=getSelection().focusNode;return !!f&&e.contains(f)&&getSelection().isCollapsed&&!!document.activeElement&&(document.activeElement.contains(e)||e.contains(document.activeElement))})()`); if (!now) throw new Error("キャレットを置けない " + k); await sleep(150); }, shown = (id) => ev(`(()=>{const q=document.querySelector('[data-segment="${id}"]').getClientRects()[0];return q.bottom>0&&q.top<innerHeight})()`), only = (a, b, k) => a.length === b.length && a.every((x, j) => j === k || x === b[j]);
  await caret(i, "End"); r.typeMs = []; for (const ch of "途中の発話を直す") { const t = Date.now(); await type(ch); await ev("new Promise(r=>requestAnimationFrame(()=>r(1)))"); r.typeMs.push(Date.now() - t); } await key("Enter"); await sleep(1000); let a = await texts(); r.mid = [t0[i], a[i]]; check({ "途中の発話に入力できる": a[i] === t0[i] + "途中の発話を直す" && only(a, t0, i) }); await click("元に戻す"); await sleep(1000); check({ "入力を元に戻せる": same(await texts(), t0) }); await click("やり直し"); await sleep(1000); check({ "やり直せる": same(await texts(), a) }); await click("元に戻す"); await sleep(1000);
  await caret(i + 1, "Home"); await key("Backspace"); await sleep(1200); a = await texts(); check({ "途中で結合できる": a.length === n - 1 && a[i] === t0[i] + t0[i + 1] && same(a.slice(0, i), t0.slice(0, i)) && same(a.slice(i + 1), t0.slice(i + 2)) }); await click("元に戻す"); await sleep(1200); check({ "結合を元に戻せる": same(await texts(), t0) });
  await caret(n - 1, "End"); await type("末尾"); await caret(2, "End"); await sleep(1000); a = await texts(); r.blur = a.at(-1).slice(-6); check({ "確定前にほかの発話へ移っても入力が消えない": a.at(-1) === t0.at(-1) + "末尾" });
  const active = () => ev("[...document.querySelectorAll('[data-band]')].find(e=>/active/i.test(e.className))?.dataset.band??null"), ids = (await segs()).map((s) => s.id); await caret(i, "Home"); await sleep(1500); r.band = [await active(), ids[i]]; check({ "本文で選んだ発話がタイムラインで示される": r.band[0] === r.band[1] });
  r.jump = []; for (const f of [0.15, 0.85]) { const id = await ev(`(()=>{const b=[...document.querySelectorAll('[data-band]')].filter(e=>{const q=e.getBoundingClientRect();return q.top>150&&q.bottom<innerHeight-150&&q.height>3});return b[Math.floor(b.length*${f})]?.dataset.band})()`); await jsel(`document.querySelector('[data-band="${id}"]')`); await sleep(1500); r.jump.push([id, await active(), await shown(id)]); } await shot("long-timeline"); check({ "タイムラインで選ぶと本文が動く": r.jump.every(([x, y, z]) => x && x === y && z) });
  await key("Escape"); await click("保存（"); await sleep(1500); await saved(); const d = readDoc(doc); check({ "保存した文書が画面と同じ": same(d.segs.map((s) => s.text), await texts()) });
});
await finish();
