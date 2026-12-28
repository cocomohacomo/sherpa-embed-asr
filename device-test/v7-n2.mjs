// 残りの項目 (docs/ux-update-device-test-items.md の 3-1・6-4)。文書は recognize で作る
import { copyFileSync } from "node:fs";
import { A, WD, asrRunning, btn, caretAt, check, click, close, dismiss, ev, existsSync, finish, importWav, join, key, launch, notices, opened, recognize, saved, segs, shot, sleep, step, text, type, until } from "./v7-lib.mjs";
const W = (n) => join(WD, n), BASE = W("base.vdoc"), texts = async () => (await segs()).map((s) => s.text), same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const open = async (name) => { if (!existsSync(BASE)) { await launch(); await importWav(join(A, "conv.wav"), BASE); await recognize(600000); await saved(); await close(); } const doc = W(name); copyFileSync(BASE, doc); await launch(doc); await opened(doc); };
const dlg = () => ev("[...document.querySelectorAll('[role=dialog],[role=alertdialog]')].map(e=>e.innerText.replace(/\\n+/g,' | ')).pop()??null");
// キャレットの画面での位置と、発話・文字の位置
const at = () => ev("(()=>{const s=getSelection(),n=s.focusNode;if(!n)return null;const g=s.getRangeAt(0).cloneRange();let q=g.getClientRects()[0];if(!q&&n.nodeType===3){const o=s.focusOffset;g.setStart(n,Math.max(0,o-1));g.setEnd(n,Math.max(1,o));q=[...g.getClientRects()].pop()}const e=(n.nodeType===1?n:n.parentElement).closest('[data-segment]');const b=document.querySelector('[data-transcript-body]');return {i:[...document.querySelectorAll('[data-segment]')].indexOf(e),o:s.focusOffset,x:Math.round(q?.x??-1),y:Math.round((q?.y??-1)+b.scrollTop),h:Math.round(q?.height??0),top:Math.round(b.scrollTop)}})()");
await step("ASRBTN", async (r) => { // 3-1: 打ちかけのまま認識の操作
  await open("asr.vdoc"); const t0 = await texts(); await caretAt(0); await type("打掛一"); await click("文字起こし（"); await sleep(1500); r.dialog = await dlg(); r.running = await asrRunning(); if (r.dialog) await click("キャンセル"); else if (r.running) { await click("文字起こしを停止"); await until(async () => !(await asrRunning()), 60000, "停止"); } await sleep(1500); r.t1 = (await texts()).slice(0, 2); r.n1 = await notices(); await dismiss();
  let k = 0; while (!(await texts())[0].includes("打掛一") && k < 4) { await click("元に戻す"); await sleep(900); k++; } r.undo1 = k; check({ "文字起こしボタンで打った文字を失わない": (await texts())[0].includes("打掛一") });
  await caretAt(1); await type("打掛二"); await key("Ctrl+Space"); await sleep(700); await click("この発話を再認識"); await sleep(1200); r.dialog2 = await dlg(); await sleep(15000); r.t2 = (await texts()).slice(0, 3); r.n2 = await notices(); await dismiss(); k = 0; while (!(await texts()).join("").includes("打掛二") && k < 4) { await click("元に戻す"); await sleep(900); k++; } r.undo2 = k; check({ "再認識しても打った文字へ戻れる": (await texts()).join("").includes("打掛二") }); await shot("asrbtn"); r.t0 = t0.slice(0, 3); await saved();
});
// 折り返しの行頭は前の行の行末と同じ文字位置なので、座標では前の行に見える。End で同じ行末へ戻ることで、同じ行にいたと確かめる
await step("KEYS", async (r) => { // 6-4: 表示の行で動く
  await open("keys.vdoc"); const t0 = await texts(); await ev("(()=>{const b=document.querySelector('[data-transcript-body]');b.style.maxWidth='420px'})()"); await sleep(500); await caretAt(1, 3); r.p = [await at()]; const go = async (k) => { await key(k); await sleep(250); const p = await at(); r.p.push([k, p]); return p; };
  const p0 = r.p[0], d1 = await go("ArrowDown"), d2 = await go("ArrowDown"), u1 = await go("ArrowUp"), e = await go("End"), h = await go("Home"), e2 = await go("End"), h2 = await go("Home"), pd = await go("PageDown"), pu = await go("PageUp"); await shot("keys");
  check({ "↓ で 1 行ずつ下がる": d1.y > p0.y && d2.y > d1.y, "↑ で元の行": Math.abs(u1.y - d1.y) < 4, "End・Home は同じ行の端": Math.abs(e.y - u1.y) < 6 && (h.i !== e.i || h.o !== e.o) && e2.i === e.i && e2.o === e.o && e2.y === e.y && h2.i === h.i && h2.o === h.o, "PageDown で大きく下がる": pd.y > d2.y, "PageUp で戻る": pu.y < pd.y, 本文は変わらない: same(await texts(), t0) });
});
await finish();
