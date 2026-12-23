// 本番を順番に回す: node v7run.mjs <zipフォルダー> <待つ版名か-> <待つ回,...> <回の名前の頭> <台本,...>。アプリは同時に1つだけ動かす
import { existsSync, readFileSync, appendFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
const [zip, ver, waits, pre, scripts] = process.argv.slice(2), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (...a) => appendFileSync(`logs/run-${pre}.txt`, `[${new Date().toISOString().slice(11, 19)}Z] ${a.join(" ")}\n`);
const has = (f, re) => existsSync(f) && re.test(readFileSync(f, "utf8"));
log("待ち", zip, ver, waits);
for (let i = 0; ; i++) {
  if (has(`logs/get-${ver}.txt`, /\] STOP/)) { log("STOP 取得に失敗"); process.exit(1); }
  const left = [ver === "-" || has(`logs/get-${ver}.txt`, /\] 完了/) ? null : ver, ...(waits === "-" ? [] : waits.split(",")).map((w) => (has(`logs/${w}.txt`, /\] (完了|想定外|STOP|全部終わり)/) ? null : w))].filter(Boolean);
  if (!left.length) break;
  if (i > 4300) { log("STOP 待ちきれない", left); process.exit(1); }
  await sleep(10000);
}
for (const spec of scripts.split(",")) { // v7a または v7a:K+W1
  const [s, only] = spec.split(":");
  await sleep(5000); log("開始", s);
  const r = spawnSync(process.execPath, [`${s}.mjs`, zip, `${pre}-${s.slice(2)}`, ...(only ? [only.replaceAll("+", ",")] : [])], { windowsHide: true, stdio: "ignore" });
  log("終了", s, String(r.status));
}
log("全部終わり");
