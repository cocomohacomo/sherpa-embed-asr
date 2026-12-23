// 残った編集の記録と、元の .vdoc の違いを読むだけ: node v7cmp.mjs <zipフォルダー> <元のファイル名,...>
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { basename, join } from "node:path";
import { inflateRawSync } from "node:zlib";
const zip = process.argv[2], names = process.argv[3].split(","), root = join(zip, readdirSync(zip).find((x) => x.includes("portable") && !x.endsWith(".zip")), "data", "recovery");
function entries(f) { const b = readFileSync(f), o = {}; let e = b.length - 22; while (b.readUInt32LE(e) !== 0x06054b50) e--; let p = b.readUInt32LE(e + 16); for (let i = 0, n = b.readUInt16LE(e + 10); i < n; i++) { const m = b.readUInt16LE(p + 10), cs = b.readUInt32LE(p + 20), nl = b.readUInt16LE(p + 28), lo = b.readUInt32LE(p + 42), name = b.toString("utf8", p + 46, p + 46 + nl); if (/\.json$/.test(name)) { const s = lo + 30 + b.readUInt16LE(lo + 26) + b.readUInt16LE(lo + 28), raw = b.subarray(s, s + cs); o[name] = (m ? inflateRawSync(raw) : raw).toString("utf8"); } p += 46 + nl + b.readUInt16LE(p + 30) + b.readUInt16LE(p + 32); } return o; }
for (const j of readdirSync(root).filter((x) => x.endsWith(".json"))) {
  const m = JSON.parse(readFileSync(join(root, j), "utf8")); if (!m.vdocPath || !names.includes(basename(m.vdocPath)) || !existsSync(m.vdocPath)) continue;
  const a = entries(m.vdocPath), b = entries(join(root, j.replace(/\.json$/, ".vdoc"))); console.log("==", m.vdocPath, m.savedAt, "seq", m.seq, Object.keys(a).join(" "));
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) if (a[k] !== b[k] && !/manifest|history|revision/i.test(k)) { const x = a[k] ?? "", y = b[k] ?? ""; let i = 0; while (i < x.length && x[i] === y[i]) i++; console.log(k, x.length, y.length, "\n 元:", x.slice(Math.max(0, i - 80), i + 500), "\n 記録:", y.slice(Math.max(0, i - 80), i + 500)); }
}
