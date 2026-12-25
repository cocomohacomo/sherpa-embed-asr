// Release の完了待ち・取得・SHA-256 照合・展開。使い方: node v7get.mjs <run> <headSha> <版名>。既存ファイルは上書きしない。
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, createReadStream, existsSync, mkdirSync, readFileSync, readdirSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
const R = dirname(fileURLToPath(import.meta.url)), [RUN, SHA, V, AFTER] = process.argv.slice(2), REPO = "cocomohacomo/desktop-asr-app";
let dl = join(R, "release-" + V); const ex = join(R, "zip-" + V), LOG = join(R, "logs", `get-${V}.txt`);
if ([dl, ex, LOG].some(existsSync)) { console.log("STOP 既にある"); process.exit(2); }
const say = (...a) => appendFileSync(LOG, `[${new Date().toISOString().slice(11, 19)}Z] ${a.join(" ")}\n`), stop = (m) => { say("STOP", m); process.exit(2); };
const walk = (d) => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(d, e.name)) : [join(d, e.name)]));
const sha = (f) => new Promise((ok, ng) => { const h = createHash("sha256"); createReadStream(f).on("data", (d) => h.update(d)).on("end", () => ok(h.digest("hex"))).on("error", ng); });
const run = (c, a, env) => spawnSync(c, a, { encoding: "utf8", windowsHide: true, timeout: 90 * 60000, env: { ...process.env, ...env } });
say("待ち", RUN, AFTER ?? "");
// 進行中の試験に回線と CPU を使わせない: logs\<AFTER>.txt が終わるまで待つ
while (AFTER && !(existsSync(`logs/${AFTER}.txt`) && /\] (全部終わり|完了|STOP)/.test(readFileSync(`logs/${AFTER}.txt`, "utf8")))) await new Promise((r) => setTimeout(r, 15000));
for (let i = 0, last = "", err = 0; ; i++) {
  if (i > 240) stop("120 分待っても終わらない");
  let v; try { v = JSON.parse(run("gh", ["run", "view", RUN, "-R", REPO, "--json", "status,conclusion,headSha"]).stdout); } catch { if (++err > 10) stop("gh に失敗"); }
  if (v) { err = 0; if (v.headSha !== SHA) stop("headSha " + v.headSha); const s = v.status + "/" + v.conclusion; if (s !== last) say((last = s)); if (v.status === "completed") { if (v.conclusion !== "success") stop("ビルド失敗"); break; } }
  await new Promise((r) => setTimeout(r, 30000));
}
// 回線が切れることがあるので、別のフォルダーへ最大 5 回取り直す
for (let k = 1; ; k++) { const d = k === 1 ? dl : dl + "-" + k; mkdirSync(d); const g = run("gh", ["run", "download", RUN, "-R", REPO, "-n", "desktop-asr-windows-x64", "-D", d]); if (g.status === 0) { dl = d; break; } if (k === 5) stop("取得失敗 " + g.stderr); say("やり直し", k, String(g.stderr).trim().slice(-160)); await new Promise((r) => setTimeout(r, 20000)); }
say("取得完了"); const got = walk(dl), sums = got.find((f) => basename(f) === "SHA256SUMS.txt"); if (!sums) stop("SHA256SUMS.txt が無い");
const want = readFileSync(sums, "utf8").trim().split(/\r?\n/).map((l) => l.match(/^([0-9a-f]{64}) [ *](.+)$/i)); if (want.length < 2 || want.some((m) => !m)) stop("SHA256SUMS の形式");
for (const m of want) { const n = basename(m[2]), f = got.filter((x) => basename(x) === n), h = f.length === 1 ? await sha(f[0]) : "?"; say(h === m[1].toLowerCase() ? "一致" : "不一致", n, h); if (h !== m[1].toLowerCase()) stop("ハッシュ"); }
const extra = got.map((f) => basename(f)).filter((n) => n !== "SHA256SUMS.txt" && !want.some((m) => basename(m[2]) === n)); say("一覧に無いファイル", extra.join(",") || "なし");
const z = run("powershell.exe", ["-NoProfile", "-Command", "$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::ExtractToDirectory($env:ZSRC,$env:ZDST)"], { ZSRC: got.find((f) => f.endsWith("-portable.zip")), ZDST: ex }); if (z.status !== 0) stop("展開失敗 " + z.stderr);
const exe = walk(ex).find((f) => basename(f) === "desktop-asr.exe"); say("EXE", exe, await sha(exe)); say("完了");
