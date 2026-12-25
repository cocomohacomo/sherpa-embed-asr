// 保存した文書の再生だけを見る (音量 5%)。文書は r70-f の写し
import { check, click, ev, finish, join, jsel, launch, notices, opened, R, readDoc, select, sleep, step, WD } from "./v7lib.mjs";
import { copyFileSync } from "node:fs";
const doc = join(WD, "play.vdoc"), src = join(R, "work", "r70-f", "FLAC.vdoc");
const pos = () => ev("(()=>{const m=document.body.innerText.match(/\\d\\d:\\d\\d(?::\\d\\d)?\\.\\d+/);return m?m[0].split(':').reduce((a,x)=>a*60+Number(x),0):null})()");
await step("PLAY", async (r) => {
  copyFileSync(src, doc); const S = readDoc(doc).segs; await launch(doc); await opened(doc); await select("select[aria-label=音量]", "5"); r.runs = [];
  for (const i of [S.length - 1, S.length - 2, 3, S.length - 1]) {
    const E = `document.querySelectorAll('[data-segment]')[${i}]`; await ev(`${E}.scrollIntoView({block:'center'})`); await sleep(800); // 送りが落ち着いてから押す
    // 折り返した発話は外枠の左上が別の発話に当たるので、最後の行の枠を押す
    await jsel(`(()=>{const q=${E},r=[...q.getClientRects()].pop();return {scrollIntoView(){},getBoundingClientRect:()=>r}})()`); await sleep(300); const caret = await ev("getSelection()?.anchorNode?.parentElement?.closest('[data-segment]')?.dataset.segment ?? null"); await click("再生（"); const p = []; for (let k = 0; k < 12; k++) { await sleep(120); p.push(await pos()); }
    await click("一時停止（", 1500).catch(() => 0); await click("停止（位置を戻す）", 1500).catch(() => 0); r.runs.push({ i, lines: await ev(`${E}.getClientRects().length`), start: S[i].start, end: S[i].end, hit: caret === S[i].id, p });
  }
  r.notices = await notices(); check({ "押した発話の中から鳴り、位置が進む": r.runs.every((x) => x.hit && Math.max(...x.p) > x.start && Math.max(...x.p) > Math.min(...x.p)), "再生のエラーが無い": !r.notices.some((n) => /playback/.test(n.code)) });
});
await finish();
