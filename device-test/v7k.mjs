// 発話を開始秒つきで出す (質の評価用)。node v7k.mjs <doc.vdoc> <from> <to>
import { openSync, readSync, fstatSync } from "node:fs";
import { inflateRawSync } from "node:zlib";
const [f, a, b] = process.argv.slice(2), fd = openSync(f, "r"), L = fstatSync(fd).size, rd = (o, n) => { const x = Buffer.alloc(n); readSync(fd, x, 0, n, o); return x; };
const t = rd(L - 70000 > 0 ? L - 70000 : 0, Math.min(L, 70000)); let e = t.length - 22; while (t.readUInt32LE(e) !== 0x06054b50) e--; const c = rd(t.readUInt32LE(e + 16), t.readUInt32LE(e + 12)), J = {}; let p = 0;
for (let i = 0; i < t.readUInt16LE(e + 10); i++) { const nl = c.readUInt16LE(p + 28), o = c.readUInt32LE(p + 42), m = c.readUInt16LE(p + 10), name = c.toString("utf8", p + 46, p + 46 + nl); if (/^(project|transcript\/transcript|speakers\/speakers)\.json$/.test(name)) { const h = rd(o, 30), r = rd(o + 30 + h.readUInt16LE(26) + h.readUInt16LE(28), c.readUInt32LE(p + 20)); J[name] = JSON.parse(m === 8 ? inflateRawSync(r) : r); } p += 46 + nl + c.readUInt16LE(p + 30) + c.readUInt16LE(p + 32); }
const R = J["project.json"].sampleRate, S = J["transcript/transcript.json"].segments, k = {}; for (const s of S) for (const x of s.speakers ?? []) k[x.speaker] = (k[x.speaker] ?? 0) + 1;
console.log("話者ごとの発話数", Object.values(k).sort((x, y) => y - x).join(","), "項目", Object.keys(S[0]).join(",")); for (const s of S) if (s.start / R >= +a && s.start / R < +b) console.log((s.start / R).toFixed(1) + "-" + (s.end / R).toFixed(1), s.text);
