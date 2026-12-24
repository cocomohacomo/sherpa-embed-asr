// 指定した試験が終わったら、自分で並べた v7run だけを止める: node v7stop.mjs <終わりを待つ回 (r50-a)> <止める回の頭,...>
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
const [w, pres] = process.argv.slice(2), log = (...a) => appendFileSync(`logs/stop-${w}.txt`, `[${new Date().toISOString().slice(11, 19)}Z] ${a.join(" ")}\n`);
log("待ち", w, pres);
for (const end = Date.now() + 4 * 3600e3; !(existsSync(`logs/${w}.txt`) && /\] (完了|想定外)/.test(readFileSync(`logs/${w}.txt`, "utf8"))); ) { if (Date.now() > end) { log("待ちきれない"); process.exit(1); } await new Promise((r) => setTimeout(r, 500)); }
await new Promise((r) => setTimeout(r, 1500)); // 試験のプログラムが終わるのを待つ (v7run は次の台本の前に 5 秒休む)
for (const p of pres.split(",")) { const r = spawnSync("powershell.exe", ["-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='node.exe'\"|?{$_.CommandLine -match ('v7run\\.mjs \\S+ \\S+ \\S+ '+$env:P+' ')}|%{Stop-Process -Id $_.ProcessId;$_.ProcessId}"], { encoding: "utf8", windowsHide: true, env: { ...process.env, P: p } }); log("止めた", p, r.stdout.trim().replace(/\s+/g, " ") || "なし"); }
