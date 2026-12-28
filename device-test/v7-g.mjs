// 声紋の引き継ぎ: 前の版で登録した声紋・作ったバックアップ (この PC 用・パスフレーズ用) を新しい版で使えること
// 使い方: node v7g.mjs <新しい版の zip フォルダー> <回の名前>。前の版は環境変数 OLDZIP (既定 zip-v21)。声紋のファイルは work の下に置き、既存の登録には触らない
import { spawnSync } from "node:child_process";
import { constants, copyFileSync, mkdirSync, readFileSync, readdirSync } from "node:fs";
import { commit, vol, A, DATA, R, WD, check, click, close, dismiss, ev, existsSync, finish, has, importWav, join, jsel, key, launch, notice, notices, readDoc, recognize, saved, segs, shot, sleep, step, type, until } from "./v7-lib.mjs";
const S = JSON.stringify, W = (n) => join(WD, n), TAG = process.argv[3], OLD = process.env.OLDZIP ?? "zip-v21", NAME = "試験花子", PASS = "test-pass-1234", STORE = W("vp.oed"), BK = join(DATA, "backups", "voiceprints");
process.env.DESKTOP_ASR_VOICEPRINT_STORE = STORE;
const list = () => ev(`[...document.querySelectorAll('section[aria-label="登録済みの話者"] li')].map(e=>e.innerText.replace(/\\s+/g,' '))`);
const metas = () => (existsSync(BK) ? readdirSync(BK) : []).filter((f) => /^vp-.*\.json$/.test(f)).map((f) => ({ id: f.slice(0, -5), ...JSON.parse(readFileSync(join(BK, f), "utf8")) })).sort((a, b) => b.createdMs - a.createdMs);
const library = async () => { await click("話者ライブラリ"); await sleep(2000); };
const dialog = async (v) => { await until(() => ev("!!document.querySelector('[role=dialog] input')"), 8000, "パスフレーズ"); await ev("document.querySelector('[role=dialog] input').focus()"); if (v) await type(v); };
const who = async (name) => { const doc = W(name + ".vdoc"); await importWav(join(A, "vp-b.wav"), doc); await recognize(300000); await saved(); const d = readDoc(doc), f = (x0, x1) => [...new Set(d.segs.filter((s) => (s.start + s.end) / 2 > x0 && (s.start + s.end) / 2 < x1).map((s) => s.speaker))]; return { first: f(0, 14), second: f(16, 99) }; };
const ok = (x) => x.first.includes(NAME) && !x.second.includes(NAME);

if (process.argv[4] === "OLDREG") {
  await step("OLDREG", async (r) => {
    const doc = W("vp-a.vdoc"); await launch(); await importWav(join(A, "vp-a.wav"), doc); await recognize(300000); await saved(); const i = readDoc(doc).segs.findIndex((s) => s.end - s.start >= 3.5);
    await jsel(`document.querySelectorAll('[data-segment]')[${i}]`); await key("Ctrl+Space"); await sleep(700); await click("この発話で声紋を登録"); await has("声紋を登録します"); await ev("(()=>{const i=document.querySelector('[role=alertdialog] input');i.focus();i.select()})()"); await type(NAME); await click("この音声で登録"); r.enroll = await notice(/^voiceprint/); await dismiss(); await close();
    await launch(); r.who = await who("vp-b-old"); await click("ホーム"); await library(); const before = new Set(metas().map((m) => m.id)); r.made = [];
    for (const p of ["", PASS]) { await click("声紋バックアップ"); await dialog(p); await click("バックアップ"); r.made.push(await notice(/^voiceprintBack/)); await dismiss(); await sleep(1500); }
    r.ids = metas().filter((m) => !before.has(m.id)); r.list = await list(); check({ "前の版で登録できる": r.enroll.code === "voiceprintEnrolled", "前の版で名前が付く": ok(r.who), "パスフレーズ用を作れる": r.ids.some((m) => /pass/i.test(m.kind)) }); r.device = metas().find((m) => /device/i.test(m.kind) && m.profiles === 1);
  });
  await finish();
}
await step("OLDVP", async (r) => {
  const c = spawnSync(process.execPath, ["v7g.mjs", OLD, TAG + "-old", "OLDREG"], { cwd: R, windowsHide: true, timeout: 20 * 60000 }); r.old = c.status; const o = JSON.parse(readFileSync(join(R, "logs", TAG + "-old.json"), "utf8")), s = o.steps.OLDREG; r.oldStep = s; check({ "前の版の準備ができた": s.ok === true });
  copyFileSync(join(R, "work", TAG + "-old", "vp.oed"), STORE, constants.COPYFILE_EXCL); const from = join(R, OLD, "desktop-asr-0.1.0-windows-x64-portable", "data", "backups", "voiceprints"); mkdirSync(BK, { recursive: true });
  const pass = s.ids.find((m) => /pass/i.test(m.kind)), want = [["この PC 用", s.device], ["パスフレーズ用", pass]];
  await launch(); await library(); r.list = await list(); check({ "前の版の登録が新しい版で見える": r.list.length === 1 && r.list[0].includes(NAME) }); await click("ホーム"); r.who = await who("vp-b-new"); await shot("oldvp"); check({ "前の版の声紋で名前が付く": ok(r.who) }); await close();
  // 起動時の整理で古い世代が消えないよう、バックアップは 1 つずつ、使う直前に写す
  await launch(); await library();
  for (const [k, m] of want) {
    for (const f of readdirSync(from).filter((f) => f.startsWith(m.id + "."))) if (!existsSync(join(BK, f))) copyFileSync(join(from, f), join(BK, f), constants.COPYFILE_EXCL);
    await jsel(`[...document.querySelectorAll('section[aria-label="登録済みの話者"] button')].find(b=>b.innerText.trim()==='削除')`); const t0 = Date.now(); await until(async () => !(await list()).length, 30000, "削除の反映", 50).catch(() => 0); (r.deleteMs ??= []).push(Date.now() - t0); await sleep(1500); const gone = await list();
    const count = () => ev(`document.querySelectorAll('section[aria-label="声紋のバックアップ一覧"] li').length`), t = Date.now(); await until(async () => (await count()) === metas().length, 30000, "一覧の更新", 50).catch(() => 0); const waitMs = Date.now() - t, at = metas().findIndex((x) => x.id === m.id), n = metas().length, shown = await count(); r["pick_" + k] = { at, n, shown, waitMs, id: m.id }; if (at < 0 || n !== shown) { check({ [k + ": 一覧に出る"]: false }); break; }
    await jsel(`document.querySelectorAll('section[aria-label="声紋のバックアップ一覧"] li')[${at}].querySelector('button')`); if (m === pass) { await dialog(PASS); await key("Enter"); } await sleep(5000); const l = await list(); r["back_" + k] = { gone, l, n: await notices() }; await shot("oldvp-" + (m === pass ? "pass" : "pc")); check({ [k + ": 前の版のバックアップから戻る"]: gone.length === 0 && l.length === 1 && l[0].includes(NAME) }); await dismiss(); if (!l.length) break;
  }
  await click("ホーム"); r.who2 = await who("vp-b-restored"); check({ "戻した声紋で名前が付く": ok(r.who2) });
});
await finish();
