// 版の取り込みと、利用者の試用版が閉じるのを待ち、出力を消音にして台本を順に回し、最後に消音を元へ戻す。アプリは終わらせない
// node v7-q.mjs <zip> <版名> <回の頭> <台本,...>
import { spawnSync } from "node:child_process";
import { appendFileSync, existsSync, readFileSync } from "node:fs";
const [zip, ver, pre, scripts] = process.argv.slice(2), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (...a) => appendFileSync(`logs/q-${pre}.txt`, `[${new Date().toISOString().slice(11, 19)}Z] ${a.join(" ")}\n`);
const ps = (...a) => String(spawnSync("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", ...a], { encoding: "utf8", windowsHide: true }).stdout).trim().replace(/\s+/g, " ");
const open = () => ps("-Command", "@(Get-Process desktop-asr -EA 0).Count") !== "0";
log("wait"); const got = () => existsSync(`logs/get-${ver}.txt`) ? readFileSync(`logs/get-${ver}.txt`, "utf8") : "";
for (let quiet = 0, i = 0; quiet < 3; i++) { if (/\] STOP/.test(got())) { log("STOP get"); process.exit(1); } if (i > 2880) { log("STOP 12h"); process.exit(1); } quiet = /\] 完了/.test(got()) && !open() ? quiet + 1 : 0; await sleep(15000); }
const before = ps("-File", "v7-mute.ps1", "-Set", "1"); log("mute", before);
try { const r = spawnSync(process.execPath, ["v7run.mjs", zip, "-", "-", pre, scripts], { windowsHide: true, stdio: "ignore" }); log("run", String(r.status)); }
finally { if (!/before mute=True/.test(before)) log("unmute", ps("-File", "v7-mute.ps1", "-Set", "0")); log("end"); }
