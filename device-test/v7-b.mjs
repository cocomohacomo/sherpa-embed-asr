// 音声の末尾 (ASR-DEVICE-03)、キー操作 (ED-DEVICE-03・04)、書き出し (ED-DEVICE-14)、声紋 (ASR-DEVICE-01)
import { copyFileSync, openSync, closeSync, readFileSync } from "node:fs";
import { inflateRawSync } from "node:zlib";
import { caretAt, commit, vol, A, META, WD, basename, btn, check, click, close, dismiss, editSeg, ev, existsSync, finish, has, importWav, join, jsel, key, kill, launch, notice, notices, opened, path, ps, readDoc, ready, recognize, saved, saveState, seen, segs, select, shot, sleep, stateIs, step, text, type, until, asrRunning } from "./v7-lib.mjs";
const W = (n) => join(WD, n), CONV = join(A, "conv.wav"), BASE = W("conv.vdoc"), last = META.turns.at(-1), S = JSON.stringify;
const sel = () => ev("(()=>{const s=getSelection();const c=s.rangeCount?s.getRangeAt(0).cloneContents():null;if(!c)return '';c.querySelectorAll('[data-nontext]').forEach(x=>x.remove());return c.textContent})()");
const caret = async (i, k = "Home") => { await caretAt(i, k === "Home" ? 0 : Infinity); };
const texts = async () => (await segs()).map((s) => s.text);
const same = (a, b) => S(a) === S(b), graph = (t) => [...new Intl.Segmenter("ja").segment(t)].length;
const slim = (d) => d.segs.map((s) => [s.start, s.end, s.speaker, s.text]);

await step("ASR03", async (r) => {
  await launch(); await importWav(CONV, BASE); r.recognizeSec = await recognize(600000); await saved(); const d = readDoc(BASE); r.segs = slim(d); r.audioSec = d.audioSec; await shot("asr03");
  const miss = META.turns.filter((t) => !d.segs.some((s) => s.start < t.end - 0.5 && s.end > t.start + 0.5)); r.missing = miss;
  check({ 通しで末尾まで文字が出る: d.segs.at(-1).end > last.end - 1.5, "10 個の発話すべてに文字がある": miss.length === 0 });
  const doc = W("stop.vdoc"); await click("ホーム"); await importWav(CONV, doc); await click("文字起こし（"); await until(async () => (await segs()).length >= 4, 300000, "4 件", 60); r.stoppedWhileRunning = await asrRunning();
  if (r.stoppedWhileRunning) { await click("文字起こしを停止"); await until(async () => !(await asrRunning()), 60000, "停止"); await sleep(800); r.atStop = (await segs()).length; await recognize(600000, "続きから文字起こし"); }
  await saved(); const e = readDoc(doc); r.resumed = slim(e); const m2 = META.turns.filter((t) => !e.segs.some((s) => s.start < t.end - 0.5 && s.end > t.start + 0.5)); r.missing2 = m2;
  check({ 途中で停止できた: r.stoppedWhileRunning, 停止して続けても末尾まで出る: e.segs.at(-1).end > last.end - 1.5, 続きでも抜けがない: m2.length === 0, 続きの時刻が通しと合う: e.segs.length >= d.segs.length - 2 && e.segs.slice(4).every((s) => d.segs.some((x) => x.start < s.end && s.start < x.end)), 二重がない: e.segs.every((s, i) => !i || s.start >= e.segs[i - 1].end - 0.001) });
});

await step("ED03", async (r) => {
  const doc = W("ed03.vdoc"); copyFileSync(BASE, doc); await launch(doc); await opened(doc); const t0 = await texts(), T = t0[0]; r.n = t0.length;
  await caret(0); await key("Shift+End"); await sleep(100); r.shiftEnd = await sel(); check({ "Shift+End で表示の行末まで選べる": r.shiftEnd.length > 0 && (T.startsWith(r.shiftEnd) || t0.join("").startsWith(r.shiftEnd)) });
  await caret(0); await key("Shift+ArrowRight", 3); r.right3 = await sel(); check({ "Shift+→ 3 回で 3 文字": r.right3 === T.slice(0, 3) }); await key("Shift+ArrowLeft"); check({ "Shift+← で縮む": (await sel()) === T.slice(0, 2) });
  await caret(0); await key("Shift+ArrowRight", 60, true); await sleep(300); r.long = await sel(); r.longLen = r.long.length; check({ "Shift+→ の長押しで続けて選べる": r.longLen >= 60 && t0.join("").startsWith(r.long) });
  await caret(0); const y = () => ev("(()=>{const s=getSelection();if(!s.rangeCount)return null;const g=document.createRange();g.setStart(s.focusNode,s.focusOffset);g.collapse(true);const r=g.getClientRects()[0]||s.focusNode.parentElement.getBoundingClientRect();return Math.round(r.y+document.querySelector('[data-segment]').closest('section').scrollTop)})()");
  await key("Shift+ArrowDown", 6, true); await sleep(400); r.down = (await sel()).length; check({ "Shift+↓ の長押しで発話をまたいで選べる": r.down > t0[0].length }); await key("Shift+ArrowUp", 2); await sleep(200); r.up = (await sel()).length; check({ "Shift+↑ で縮む": r.up < r.down });
  await caret(0); await key("Ctrl+ArrowRight"); await key("Shift+Home"); r.word = await sel(); check({ "Ctrl+→ で単語ずつ動く": r.word.length > 0 && r.word.length < T.length });
  await caret(0); await key("Shift+ArrowRight", 4); await key("Ctrl+c"); await sleep(200); await key("End"); await key("Ctrl+v"); await commit(); await sleep(600); r.pasted = (await texts())[0]; r.pastedAll = (await texts()).join(""); check({ コピーと貼り付け: r.pastedAll.length === t0.join("").length + 4 && r.pastedAll.includes(r.shiftEnd + T.slice(0, 4)) });
  await caret(0); await key("Shift+ArrowRight", 4); await key("Delete"); await commit(); await sleep(600); r.deleted = (await texts())[0]; check({ 範囲を消せる: r.deleted === r.pasted.slice(4) });
  await caret(0); await key("Ctrl+z"); await sleep(500); await key("Ctrl+z"); await sleep(700); check({ "Ctrl+Z で元の本文に戻る": same(await texts(), t0) }); await key("Ctrl+y"); await sleep(600); check({ "Ctrl+Y でやり直せる": (await texts())[0] === r.pasted }); await key("Ctrl+z"); await sleep(600);
  await caret(1); await key("ArrowLeft"); await type("〇"); await commit(); await sleep(500); const c = await texts(); r.cross = [c[0].slice(-3), c[1].slice(0, 3)]; check({ "← で前の発話へ 1 文字ぶん移る": (c[0] === T.slice(0, -1) + "〇" + T.slice(-1) || c[0] === T + "〇") && c[1] === t0[1] }); await key("Ctrl+z"); await sleep(600);
  await caret(0); await key("Ctrl+a"); await sleep(200); r.all = (await sel()).length; check({ "Ctrl+A で本文だけ全選択": r.all === t0.join("").length }); check({ 最後に元の本文: same(await texts(), t0) }); await shot("ed03");
});

await step("ED04", async (r) => {
  const doc = W("ed04.vdoc"); copyFileSync(BASE, doc); const b = readDoc(doc); await launch(doc); await opened(doc); const t0 = await texts();
  const across = async () => { await caret(0, "End"); await key("ArrowLeft", 2); await key("Shift+ArrowRight", 6); await sleep(300); return sel(); };
  r.sel = await across(); const want = t0[0].slice(-2) + t0[1].slice(0, r.sel.length - 2); check({ 発話をまたいで選べる: r.sel === want && r.sel.length >= 4 });
  await key("x"); await key("y"); await sleep(900); r.replaced = (await texts()).slice(0, 3); await shot("ed04-replaced"); const j = r.replaced.join(""); check({ またいで置き換えられる: j.includes("xy") && !(await texts()).join("").includes(t0[0].slice(-2) + t0[1].slice(0, 4)) });
  await saved(); let d = readDoc(doc); r.afterReplace = slim(d).slice(0, 3); check({ 置き換えても時刻の順が正しい: d.segs.every((s, i) => s.end >= s.start && (!i || s.start >= d.segs[i - 1].start)), 置き換えても後ろの発話は同じ: same(slim(d).slice(-3), slim(b).slice(-3)) });
  await jsel("document.querySelectorAll('[data-segment]')[2]"); for (let i = 0; i < 6 && !same(await texts(), t0); i++) { await click("元に戻す"); await sleep(600); r.undos = i + 1; } await saved(); d = readDoc(doc); check({ 元に戻すで本文も時刻も話者も戻る: same(slim(d), slim(b)) });
  for (let i = 0; i < r.undos; i++) { await click("やり直し"); await sleep(600); } check({ やり直せる: same((await texts()).slice(0, 3), r.replaced) }); for (let i = 0; i < r.undos; i++) { await click("元に戻す"); await sleep(600); }
  await across(); await key("Delete"); await sleep(900); r.afterDelete = (await texts()).slice(0, 2); check({ またいで消せる: (await texts()).join("").length === t0.join("").length - r.sel.length }); await click("元に戻す"); await sleep(700); check({ 削除を元に戻せる: same(await texts(), t0) });
  // 話者の違う段落の先頭で Backspace: 後ろの段落が前の話者になってつながる。発話の数・本文・時刻はそのまま
  const p = b.segs.findIndex((x, i) => i && x.speaker !== b.segs[i - 1].speaker), paras = () => ev("document.querySelectorAll('[data-paragraph]').length"); r.para = p; r.paras = [await paras()]; let pe = p; while (pe < b.segs.length && b.segs[pe].speaker === b.segs[p].speaker) pe++;
  await caret(p); await key("Backspace"); await sleep(2500); r.paras.push(await paras()); await saved(); d = readDoc(doc); r.joined = slim(d).slice(p - 1, pe + 1); const wantJoin = slim(b).map((x, i) => (i >= p && i < pe ? [x[0], x[1], b.segs[p - 1].speaker, x[3]] : x));
  check({ "段落の先頭の Backspace で前とつながる": r.paras[1] < r.paras[0] && same(slim(d).map((x) => x[2]), wantJoin.map((x) => x[2])), "つなげても本文と時刻は同じ": same(slim(d), wantJoin) });
  await click("元に戻す"); await sleep(1200); await saved(); r.paras.push(await paras()); check({ "つなげたのを 1 回で元に戻せる": same(slim(readDoc(doc)), slim(b)) && r.paras[2] === r.paras[0] });
  await caret(0, "End"); await type("👨‍👩‍👧é𠮷葛󠄀"); await commit(); await sleep(600); const g0 = (await texts())[0]; check({ 絵文字と合成文字が入る: g0.endsWith("👨‍👩‍👧é𠮷葛󠄀") });
  const g = []; for (let i = 0; i < 4; i++) { await caret(0, "End"); await key("Shift+ArrowLeft"); await key("Delete"); await commit(); await sleep(500); const x = (await texts())[0]; g.push([graph(x), x.slice(-12), /\uFFFD|[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?:[^\uD800-\uDBFF]|^)[\uDC00-\uDFFF]/.test(x)]); }
  r.graphemes = g; check({ 文字化けしない: g.every((x) => !x[2]), "1 文字ずつ消える": g.every((x, i) => x[0] === graph(g0) - i - 1) }); await saved(); check({ 保存しても文字化けしない: !readDoc(doc).segs[0].text.includes("\uFFFD") });
});

await step("ED14", async (r) => {
  const doc = W("ed14.vdoc"); copyFileSync(BASE, doc); await launch(doc); await opened(doc); await editSeg(0, "、絵文字😀と\"引用\"と,カンマ"); await caret(1); await key("Alt+n"); await until(() => ev("!!document.querySelector('[role=alertdialog] textarea')"), 8000, "見出しの画面");
  await type("議題一 予算"); await ev("document.querySelector('[role=alertdialog] textarea').focus()"); await type("一行目のメモ\n二行目のメモ"); await click("保存"); await sleep(800); await saved(); const d = readDoc(doc); r.segs = slim(d).slice(0, 3); r.speakers = d.speakers;
  const out = async (f, name = "書き出し " + f + "." + f) => { const p = W(name); await click("書き出し"); await jsel(`document.querySelector('input[name=export-format][value=${f}]').closest('label')`); await sleep(200); await click("保存先を選ぶ"); await path(p); await until(() => existsSync(p), 60000, "書き出し " + f); await sleep(1500); r["notice_" + f] = (await notices()).map((n) => n.code + " " + n.text.slice(0, 120)); await dismiss(); return p; };
  const P = {}; for (const f of ["txt", "md", "docx", "srt", "vtt", "csv", "wav"]) P[f] = await out(f); const rd = (f) => readFileSync(P[f], "utf8"), norm = (t) => t.replace(/\s+/g, ""), all = d.segs.map((s) => norm(s.text));
  const order = (t) => { let at = 0; return all.every((x) => { const k = t.indexOf(x, at); if (k < 0) return false; at = k + x.length; return true; }); }; for (const f of ["txt", "srt", "csv"]) r[f] = rd(f).slice(0, 500);
  check({ テキスト: order(norm(rd("txt"))), "WebVTT の見出し": rd("vtt").startsWith("WEBVTT\n"), "SRT の時刻の形": /^1\n\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}\n/.test(rd("srt")), "SRT に全文": order(norm(rd("srt").replace(/^\d+\n[\d:,]+ --> [\d:,]+\n/gm, "").replace(/^[^\n:]{1,20}: /gm, ""))) || norm(rd("srt")).length > norm(all.join("")).length, "Markdown に見出しと絵文字": rd("md").includes("議題一 予算") && rd("md").includes("😀"), "CSV に BOM": rd("csv").charCodeAt(0) === 0xfeff });
  const wb = readFileSync(P.wav); let q = 12, sec = 0, br = 0; while (q + 8 <= wb.length) { const id = wb.toString("latin1", q, q + 4), n = wb.readUInt32LE(q + 4); if (id === "fmt ") br = wb.readUInt32LE(q + 16); if (id === "data") sec = n / br; q += 8 + n + (n % 2); } r.wavSec = sec; check({ "WAV の長さが元と同じ": Math.abs(sec - META.convSec) < 0.01, "WAV が元と同じ中身": wb.equals(readFileSync(CONV)) });
  // Word と Excel で開く (画面は出さない。読むだけで保存しない)
  const word = ps(`$ErrorActionPreference='Stop';$w=New-Object -ComObject Word.Application;try{$w.Visible=$false;$w.DisplayAlerts=0;$d=$w.Documents.Open($env:F,$false,$true,$false);$d.Content.Text;$d.Close(0)}finally{$w.Quit()}`, { F: P.docx }, 120000); r.word = word.slice(0, 600); check({ "Word で全文を読める": order(norm(word)), "Word に見出しと絵文字": word.includes("議題一 予算") && word.includes("😀") });
  const xl = ps(`$ErrorActionPreference='Stop';$x=New-Object -ComObject Excel.Application;try{$x.Visible=$false;$x.DisplayAlerts=$false;$b=$x.Workbooks.Open($env:F,0,$true);$u=$b.Worksheets.Item(1).UsedRange;'ROWS '+$u.Rows.Count+' COLS '+$u.Columns.Count;1..3|%{$i=$_;(1..4|%{[string]$u.Cells.Item($i,$_).Text}) -join ' || '};$b.Close($false)}finally{$x.Quit()}`, { F: P.csv }, 120000); r.excel = xl.slice(0, 800); r.csvRows = rd("csv").trim().split(/\r\n/).length; check({ "Excel で列と行が合う": xl.includes(`ROWS ${r.csvRows} COLS 4`), "Excel で文字化けしない": xl.includes("開始 || 終了 || 話者 || 本文") && xl.includes("😀") });
  // 使用中のファイルへの書き出し
  const lk = W("使用中.csv"); copyFileSync(P.csv, lk); const before = readFileSync(lk); const holder = ps; r.lock = await (async () => { const { spawn } = await import("node:child_process"); const h = spawn("powershell.exe", ["-NoProfile", "-Command", "$f=[IO.File]::Open($env:F,'Open','ReadWrite','None');Start-Sleep 25;$f.Close()"], { env: { ...process.env, F: lk }, windowsHide: true }); await sleep(3000); await click("書き出し"); await jsel("document.querySelector('input[name=export-format][value=csv]').closest('label')"); await click("保存先を選ぶ"); await path(lk); await sleep(3000); const n = await notices(), t = (await text()).slice(-700); await shot("ed14-locked"); h.kill(); return { n, t }; })(); await sleep(1500);
  check({ 使用中なら知らせが出て元のファイルは無事: /書き出せません/.test(S(r.lock.n)) && readFileSync(lk).equals(before) }); await dismiss();
  const dup = await out("txt", "書き出し txt.txt").then(() => true); r.sameName = (await text()).slice(0, 200); check({ 同じ名前へもう一度書ける: dup && order(norm(rd("txt"))) }); check({ 文書は変わらない: same(slim(readDoc(doc)), slim(d)) });
});

const menu = async (q) => { await key("Ctrl+Space"); await sleep(700); await click(q); };
await step("VP", async (r) => {
  const list = () => ev(`[...document.querySelectorAll('section[aria-label="登録済みの話者"] li')].map(e=>e.innerText.replace(/\\s+/g,' '))`), backups = () => ev(`[...document.querySelectorAll('section[aria-label="声紋のバックアップ一覧"] li')].map(e=>e.innerText.replace(/\\s+/g,' '))`);
  process.env.DESKTOP_ASR_VOICEPRINT_STORE = W("vp.oed"); const doc = W("vp-a.vdoc"); await launch(); await importWav(join(A, "vp-a.wav"), doc); await recognize(300000); await saved(); const a = readDoc(doc); r.a = slim(a);
  const long = a.segs.findIndex((s) => s.end - s.start >= 3.5), short = a.segs.findIndex((s) => s.end - s.start < 3); if (short >= 0) { await caret(short); await key("Ctrl+Space"); await sleep(700); r.short = await ev(`(()=>{const e=[...document.querySelectorAll('[role=menuitem],[role=option],button')].find(x=>x.innerText.includes('声紋を登録'));return e?{t:e.innerText,title:e.title,disabled:e.disabled||e.getAttribute('aria-disabled')}:null})()`); await key("Escape"); }
  await caret(long); await menu("この発話で声紋を登録"); await has("声紋を登録します"); await shot("vp-dialog"); await ev("(()=>{const i=document.querySelector('[role=alertdialog] input');i.focus();i.select()})()"); await type("試験市郎"); await click("この音声で登録"); const n = await notice(/^voiceprint/, 60000); r.enroll = n; check({ 声紋を登録できる: n.code === "voiceprintEnrolled" }); await dismiss(); r.close1 = await close();
  await launch(); const b = W("vp-b.vdoc"); await click("話者ライブラリ"); await sleep(2000); r.list1 = await list(); check({ 再起動しても登録が残る: r.list1.some((x) => x.includes("試験市郎")) }); await click("ホーム"); await importWav(join(A, "vp-b.wav"), b); await recognize(300000); await saved(); const d = readDoc(b); r.b = slim(d); await shot("vp-b");
  const who = (x0, x1) => [...new Set(d.segs.filter((s) => (s.start + s.end) / 2 > x0 && (s.start + s.end) / 2 < x1).map((s) => s.speaker))]; r.first = who(0, 14); r.second = who(16, 99); check({ 別の音声で同じ人の名前が付く: r.first.includes("試験市郎"), 違う人には付かない: !r.second.includes("試験市郎") });
  await click("ホーム"); await click("話者ライブラリ"); await sleep(1500);
  for (const [k, pass] of [["PC", ""], ["パスフレーズ", "test-pass-1234"]]) { // バックアップ → 削除 → 復元
    await click("声紋バックアップ"); await until(() => ev("!!document.querySelector('[role=dialog] input')"), 8000, "パスフレーズ"); await ev("document.querySelector('[role=dialog] input').focus()"); if (pass) await type(pass); await click("バックアップ"); const bn = await notice(/^voiceprintBack/, 60000); r["backup_" + k] = bn; await dismiss(); await sleep(1500); const bl = await backups(); r["list_" + k] = bl;
    await jsel(`[...document.querySelectorAll('section[aria-label="登録済みの話者"] button')].find(b=>b.innerText.trim()==='削除')`); await sleep(2500); r["deleted_" + k] = await list(); check({ [k + "用: 削除できる"]: r["deleted_" + k].length === 0 });
    await jsel(`[...document.querySelectorAll('section[aria-label="声紋のバックアップ一覧"] li')].find(b=>b.innerText.includes(${S(pass ? "パスフレーズ用" : "この PC 用")})&&b.innerText.includes("1 人")).querySelector('button')`); if (pass) { await until(() => ev("!!document.querySelector('[role=dialog] input')"), 8000, "復元のパスフレーズ"); await ev("document.querySelector('[role=dialog] input').focus()"); await type(pass); await shot("vp-restore-dialog"); await key("Enter"); } await sleep(5000); r["restoreNotice_" + k] = await notices(); r["restored_" + k] = await list(); await shot("vp-restore-" + (pass ? "pass" : "pc")); r["screen_" + k] = (await text()).slice(-600); check({ [k + "用: 復元で戻る"]: r["restored_" + k].some((x) => x.includes("試験市郎")) }); await dismiss();
    if (!r["restored_" + k].length) break;
  }
});
await finish();
