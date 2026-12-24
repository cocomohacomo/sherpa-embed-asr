// 試験の台本を非公開リポジトリから取り、SHA-256 を照合して置く。node v7put.mjs <commit> 名前:sha256 ...
// 置き換えるのは自分が置いた v7* の台本だけ (前の版は v7old\ に残す)。
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
const R = dirname(fileURLToPath(import.meta.url)), [ref, ...list] = process.argv.slice(2);
for (const a of list) {
  const [name, want] = a.split(":"); if (!/^v7[\w-]+\.(mjs|ps1|wav|mp4|mov|mkv|ogg|m4a|mp3)$/.test(name)) throw new Error("名前 " + name);
  const r = spawnSync("gh", ["api", "-H", "Accept: application/vnd.github.raw", `repos/cocomohacomo/sherpa-embed-asr/contents/device-test/${name}?ref=${ref}`], { windowsHide: true, maxBuffer: 1 << 26 });
  const h = createHash("sha256").update(r.stdout).digest("hex");
  if (!h.startsWith(want)) { console.log("不一致", name, h, String(r.stderr)); process.exitCode = 1; continue; }
  const f = join(R, name); if (existsSync(f)) { mkdirSync(join(R, "v7old"), { recursive: true }); renameSync(f, join(R, "v7old", Date.now() + "-" + name)); }
  writeFileSync(f, r.stdout, { flag: "wx" }); console.log("OK", name, r.stdout.length);
}
