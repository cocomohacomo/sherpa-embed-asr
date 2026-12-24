// 版どうしの比較 (PR 171): 話者識別のありとなしで、速さ・アプリの最大メモリ・文を測る。結果は v7qc.mjs で並べる
import { copyFileSync } from "node:fs";
import { join } from "node:path";
import { A, EXE, META, WD, check, click, close, css, ev, finish, importWav, launch, notices, ps, readDoc, recognize, saved, sleep, step } from "./v7lib.mjs";
const W = (n) => join(WD, n), slim = (d) => d.segs.map((s) => [s.start, s.end, s.speaker, s.text]);
const SW = '[role=switch][aria-label="全プロジェクト共通の既定: 話者識別"]';
const flat = (t) => (t ?? "").normalize("NFKC").replace(/[\s\p{P}\p{S}]/gu, "");
function dist(a, b) { a = [...a]; b = [...b]; let p = b.map((_, j) => j + 1); p.unshift(0); for (let i = 1; i <= a.length; i++) { const q = [i]; for (let j = 1; j <= b.length; j++) q[j] = Math.min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); p = q; } return p[b.length]; }
// 最大値は OS がアプリの本体について数えたもの (画面の WebView2 は別)
const peak = () => { const v = ps(`$p=Get-CimInstance Win32_Process|?{$_.ExecutablePath -eq $env:X};$q=Get-Process -Id $p.ProcessId;'{0} {1} {2}' -f [int]($q.PeakWorkingSet64/1MB),[int]($q.PeakPagedMemorySize64/1MB),[int]$q.CPU`, { X: EXE }).trim().split(/\s+/).map(Number); return { peakWsMB: v[0], peakPrivateMB: v[1], cpuSec: v[2] }; };
// 今の値 (専用/実)。認識が終わった後にメモリが返るかを見る
const now = () => { const v = ps(`$p=Get-CimInstance Win32_Process|?{$_.ExecutablePath -eq $env:X};$q=Get-Process -Id $p.ProcessId;'{0} {1}' -f [int]($q.WorkingSet64/1MB),[int]($q.PrivateMemorySize64/1MB)`, { X: EXE }).trim().split(/\s+/).map(Number); return { wsMB: v[0], privateMB: v[1] }; };
async function speakers(on) {
  await click("設定"); await sleep(1000); await click("話者・辞書"); await sleep(600);
  const get = () => ev(`document.querySelector(${JSON.stringify(SW)})?.getAttribute('aria-checked')`);
  if ((await get()) !== String(on)) { await css(SW); await sleep(1500); } const v = await get(); await click("ホーム"); await sleep(800);
  if (v !== String(on)) throw new Error("話者識別が変わらない " + v);
}
async function measure(r, wav, loops, on, reps) {
  await launch(); await sleep(1500); await speakers(on); r.before = peak(); r.runs = [];
  for (let k = 0; k < reps; k++) { const w = W(`${on ? "on" : "off"}-${loops}-${k}.wav`), doc = w.replace(/wav$/, "vdoc"); copyFileSync(wav, w); if (k) await click("ワークスペース"); await importWav(w, doc); const sec = await recognize(3 * 3600e3); if (loops > 1) { r.idle = { 直後: now() }; await sleep(60000); r.idle["1 分後"] = now(); } await saved(); const d = readDoc(doc); r.runs.push({ sec, n: d.segs.length, speakers: new Set(d.segs.map((s) => s.speaker).filter(Boolean)).size }); r.segs = slim(d); }
  r.after = peak(); r.notices = await notices(); r.miss = []; r.cut = [];
  for (let k = 0; k < loops; k++) for (const t of META.turns) { const a = k * META.loopSec + t.start, b = k * META.loopSec + t.end, hit = r.segs.filter((s) => (s[0] + s[1]) / 2 > a - 0.5 && (s[0] + s[1]) / 2 < b + 0.5); if (!hit.length) r.miss.push([k, t.start]); }
  // 正解は同じ文の繰り返しなので、1 周ごとに比べる
  let e = 0, n = 0; for (let k = 0; k < loops; k++) { const ref = flat(META.turns.map((t) => t.text).join("")), hyp = flat(r.segs.filter((s) => (s[0] + s[1]) / 2 >= k * META.loopSec && (s[0] + s[1]) / 2 < (k + 1) * META.loopSec).map((s) => s[3]).join("")); e += dist(ref, hyp); n += [...ref].length; } r.cer = +((100 * e) / n).toFixed(2);
  await click("ワークスペース"); await sleep(800); await speakers(true); await close(); check({ "発話が丸ごと消えない": r.miss.length === 0, "話者識別の設定どおり": on ? r.runs[0].speakers >= 2 : r.runs[0].speakers === 0, "失敗の知らせが出ない": !r.notices.some((x) => /asrFinal|asrError|asrFailed|engineConfigFailed/.test(x.code)) });
}
await step("T10ON", (r) => measure(r, join(A, "conv.wav"), 1, true, 3));
await step("T10OFF", (r) => measure(r, join(A, "conv.wav"), 1, false, 3));
await step("H1ON", (r) => measure(r, join(A, "hour.wav"), META.hourLoops, true, 1));
await step("H1OFF", (r) => measure(r, join(A, "hour.wav"), META.hourLoops, false, 1));
await finish();
