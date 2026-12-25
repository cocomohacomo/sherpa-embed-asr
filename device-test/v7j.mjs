// 保存した .vdoc と写した録音ファイル (.jrn) を突き合わせる。読み取りだけ。node v7j.mjs <doc.vdoc> <x.jrn> [recovery.vdoc]
import { openSync, readSync, fstatSync, closeSync } from "node:fs";
import { inflateRawSync } from "node:zlib";
import { createHash } from "node:crypto";
export function zip(f) {
  const fd = openSync(f, "r"), size = fstatSync(fd).size, rd = (o, n) => { const b = Buffer.alloc(n); let p = 0; while (p < n) { const k = readSync(fd, b, p, Math.min(n - p, 1 << 28), o + p); if (!k) throw new Error("短い"); p += k; } return b; };
  const tl = Math.min(size, 70000), t = rd(size - tl, tl); let e = tl - 22; while (e >= 0 && t.readUInt32LE(e) !== 0x06054b50) e--; if (e < 0) throw new Error("zip ではない");
  const b = rd(t.readUInt32LE(e + 16), t.readUInt32LE(e + 12)), out = new Map(); let p = 0;
  for (let i = 0; i < t.readUInt16LE(e + 10); i++) { const nl = b.readUInt16LE(p + 28), m = b.readUInt16LE(p + 10), name = b.toString("utf8", p + 46, p + 46 + nl); let c = b.readUInt32LE(p + 20), u = b.readUInt32LE(p + 24), o = b.readUInt32LE(p + 42); for (let q = p + 46 + nl; q < p + 46 + nl + b.readUInt16LE(p + 30); q += 4 + b.readUInt16LE(q + 2)) if (b.readUInt16LE(q) === 1) { let k = q + 4; const g = () => { const v = Number(b.readBigUInt64LE(k)); k += 8; return v; }; if (u === 0xffffffff) u = g(); if (c === 0xffffffff) c = g(); if (o === 0xffffffff) o = g(); } out.set(name, { size: u, get: () => { const h = rd(o, 30), r = rd(o + 30 + h.readUInt16LE(26) + h.readUInt16LE(28), c); return m === 8 ? inflateRawSync(r) : r; } }); p += 46 + nl + b.readUInt16LE(p + 30) + b.readUInt16LE(p + 32); }
  out.close = () => closeSync(fd); return out;
}
export function* flac(B) { // 1 フレームずつ [ch][n] の Int32Array
  let p = 4, last = 0; while (!last) { last = B[p] >> 7; p += 4 + B.readUIntBE(p + 1, 3); }
  let pos = p, acc = 0, nb = 0;
  const bits = (n) => { let v = 0; while (n > 0) { if (!nb) { acc = B[pos++]; nb = 8; } const k = Math.min(n, nb); v = v * (1 << k) + ((acc >> (nb - k)) & ((1 << k) - 1)); nb -= k; n -= k; } return v; };
  const sb = (n) => { const v = bits(n); return n && v >= 2 ** (n - 1) ? v - 2 ** n : v; };
  const un = () => { let q = 0; for (;;) { if (!nb) { acc = B[pos++]; nb = 8; if (acc === undefined) throw new Error("末尾"); } const r = acc & ((1 << nb) - 1); if (!r) { q += nb; nb = 0; continue; } const z = nb - 1 - (31 - Math.clz32(r)); q += z; nb -= z + 1; return q; } };
  const FIX = [[], [1], [2, -1], [3, -3, 1], [4, -6, 4, -1]]; let no = 0;
  while (pos < B.length) {
    if (B[pos] !== 0xff || (B[pos + 1] & 0xfe) !== 0xf8) throw new Error("同期 " + pos); pos += 2;
    const bs = B[pos] >> 4, sr = B[pos] & 15, ca = B[pos + 1] >> 4, ss = (B[pos + 1] >> 1) & 7; pos += 2;
    let x = B[pos++], num = x; if (x >= 0xc0) { let k = Math.clz32(~(x << 24)) - 1; num = x & (0x3f >> k); while (k--) num = num * 64 + (B[pos++] & 63); } if (num !== no++) throw new Error(`番号 ${num} != ${no - 1}`);
    let n = bs === 1 ? 192 : bs < 6 ? 576 << (bs - 2) : bs === 6 ? B[pos++] + 1 : bs === 7 ? ((pos += 2), B.readUInt16BE(pos - 2) + 1) : 256 << (bs - 8);
    if (sr === 12) pos++; else if (sr > 12) pos += 2; pos++; if (ss !== 4 && ss !== 0) throw new Error("bit 深さ " + ss);
    const chs = ca < 8 ? ca + 1 : 2, out = []; nb = 0;
    for (let c = 0; c < chs; c++) {
      let bps = 16 + ((ca === 8 && c === 1) || (ca === 9 && c === 0) || (ca === 10 && c === 1) ? 1 : 0); bits(1); const ty = bits(6); let w = 0; if (bits(1)) w = un() + 1; bps -= w; const a = new Int32Array(n);
      if (ty === 0) a.fill(sb(bps)); else if (ty === 1) for (let i = 0; i < n; i++) a[i] = sb(bps); else {
        const lpc = ty >= 32, ord = lpc ? ty - 31 : ty - 8; if (!lpc && (ord < 0 || ord > 4)) throw new Error("型 " + ty); for (let i = 0; i < ord; i++) a[i] = sb(bps);
        let co = FIX[ord], sh = 0; if (lpc) { const pr = bits(4) + 1; sh = sb(5); co = []; for (let i = 0; i < ord; i++) co.push(sb(pr)); }
        const me = bits(2), po = bits(4), pb = me ? 5 : 4, parts = 1 << po; let i = ord;
        for (let q = 0; q < parts; q++) { const cnt = (n >> po) - (q ? 0 : ord), k = bits(pb); if (k === (1 << pb) - 1) { const r = bits(5); for (let j = 0; j < cnt; j++) a[i++] = r ? sb(r) : 0; } else for (let j = 0; j < cnt; j++) { const v = un() * 2 ** k + bits(k); a[i++] = v % 2 ? -(v + 1) / 2 : v / 2; } }
        for (let i = ord; i < n; i++) { let s = 0; for (let j = 0; j < ord; j++) s += co[j] * a[i - 1 - j]; a[i] += sh ? Math.floor(s / 2 ** sh) : s; }
      }
      if (w) for (let i = 0; i < n; i++) a[i] *= 2 ** w; out.push(a);
    }
    nb = 0; pos += 2; const [l, r] = out;
    if (ca === 8) for (let i = 0; i < n; i++) r[i] = l[i] - r[i]; else if (ca === 9) for (let i = 0; i < n; i++) l[i] += r[i]; else if (ca === 10) for (let i = 0; i < n; i++) { const m = l[i] * 2 + (r[i] & 1); l[i] = (m + r[i]) >> 1; r[i] = (m - r[i]) >> 1; }
    yield out;
  }
}
export function* journal(f) { // ブロックごとに Float32Array (インターリーブ)
  const fd = openSync(f, "r"), L = fstatSync(fd).size, h = Buffer.alloc(32); readSync(fd, h, 0, 32, 0); const ch = h.readUInt16LE(10), rate = h.readUInt32LE(12); yield { ch, rate, L };
  let p = 32, want = 0; const k = Buffer.alloc(20);
  while (p + 20 <= L) { readSync(fd, k, 0, 20, p); if (k.toString("latin1", 0, 4) !== "BLK1") throw new Error("ブロック " + p); const n = k.readUInt32LE(4), first = Number(k.readBigUInt64LE(8)); if (first !== want) throw new Error(`飛び ${want}→${first}`); const len = n * ch * 4; if (p + 20 + len > L) break; const b = Buffer.alloc(len); readSync(fd, b, 0, len, p + 20); yield new Float32Array(b.buffer, b.byteOffset, n * ch); want += n; p += 20 + len; }
  closeSync(fd); if (p !== L) console.log("末尾の半端", L - p);
}
if (process.argv[2] === "text") { // node v7j.mjs text <doc> <from> <to>: 発話を時刻つきで出す (質の評価用)
  const [f, a, b] = process.argv.slice(3), z = zip(f), g = (n) => JSON.parse(z.get(n).get("utf8")), r = g("project.json").sampleRate, S = g("transcript/transcript.json").segments, k = {}; for (const s of S) for (const x of s.speakers ?? []) k[x.speaker] = (k[x.speaker] ?? 0) + 1;
  console.log("話者ごとの発話数", Object.values(k).sort((x, y) => y - x).join(","), "項目", Object.keys(S[0]).join(",")); for (const s of S) if (s.start / r >= +a && s.start / r < +b) console.log((s.start / r).toFixed(1) + "-" + (s.end / r).toFixed(1), s.text); process.exit(0);
}
const [doc, jrn, rec] = process.argv.slice(2), t0 = Date.now(), Z = zip(doc), J = (z, n) => JSON.parse(z.get(n).get("utf8")), pr = J(Z, "project.json"), tr = J(Z, "transcript/transcript.json");
console.log("中身", JSON.stringify([...Z].map(([n, v]) => [n, v.size]))); console.log("音声", JSON.stringify(pr.audio), "rate", pr.sampleRate);
const raw = Z.get(pr.audio.entry ?? pr.audio.path).get(), sha = createHash("sha256").update(raw).digest("hex"); console.log("SHA-256", sha, "manifest にある", (Z.get("manifest.json")?.get("utf8").toString("utf8") ?? "").includes(sha));
const G = journal(jrn), H = G.next().value; let cur = null, ci = 0, N = 0, diff = 0, bad = 0, over = 0; const rate = H.rate, sec = []; let e = 0, z = 0;
for (const f of flac(raw)) { const n = f[0].length; if (f.length !== H.ch) throw new Error("ch"); for (let i = 0; i < n; i++) { for (let c = 0; c < H.ch; c++) { while (!cur || ci >= cur.length) { const g = G.next(); if (g.done) throw new Error("録音ファイルの方が短い " + N); cur = g.value; ci = 0; } const v = cur[ci++], d = Math.abs(f[c][i] / 32768 - v); if (d > diff) diff = d; if (d > 1 / 32768 + 1e-9) bad++; if (Math.abs(v) >= 1) over++; e += v * v; if (v !== 0) z++; } if (++N % rate === 0) { sec.push([e, z]); e = z = 0; } } }
let rest = cur ? cur.length - ci : 0; for (const g of G) rest += g.length;
console.log(JSON.stringify({ ms: Date.now() - t0, frames: N, sec: N / rate, framesMatch: N === pr.audio.frames, 録音ファイルの余り: rest / H.ch, 最大の差x32768: diff * 32768, 差が大きい数: bad, 振り切れ: over }));
const db = ([e]) => e ? +(10 * Math.log10(e / rate / H.ch)).toFixed(1) : null; let runs = [], s = 0; for (let i = 1; i <= sec.length; i++) if (i === sec.length || !!sec[i][1] !== !!sec[s][1]) { runs.push([s, i - s, sec[s][1] ? "音" : "無音0"]); s = i; }
console.log("音/完全な無音の区間 (開始秒,長さ)", runs.length, JSON.stringify(runs.slice(0, 40)));
const S = tr.segments, T = (x) => x / pr.sampleRate, end = Math.max(...S.map((x) => T(x.end))); let ord = 0, neg = 0, ovl = 0, gaps = [], cov = 0, dup = 0, pe = 0; const chars = S.reduce((a, x) => a + x.text.length, 0);
S.forEach((x, i) => { const a = T(x.start), b = T(x.end); if (b <= a) neg++; if (i && x.start < S[i - 1].start) ord++; if (a < pe - 0.01) ovl++; if (a - pe > 5) { let l = sec.slice(Math.ceil(pe), Math.floor(a)), m = l.reduce((q, y) => q + y[0], 0) / (l.length || 1); gaps.push([+pe.toFixed(1), +(a - pe).toFixed(1), db([m])]); } cov += Math.max(0, b - Math.max(a, pe)); pe = Math.max(pe, b); if (i && x.text === S[i - 1].text) dup++; });
const loud = sec.findLastIndex((x) => x[1]) + 1; console.log(JSON.stringify({ 発話: S.length, 文字: chars, 最後の発話の終わり: end, 音の終わり: loud, 音の終わりより後の発話: S.filter((x) => T(x.start) > loud).length, 空: S.filter((x) => !x.text.trim()).length, 時刻が逆: ord, 長さ0以下: neg, 重なり: ovl, 前と同文: dup, 覆い率: +(cov / loud).toFixed(3), 最長発話: Math.max(...S.map((x) => T(x.end - x.start))).toFixed(1), "5秒超の空き(開始,長さ,dB)": gaps }));
const m5 = []; for (let i = 0; i < loud; i += 300) { const l = sec.slice(i, Math.min(i + 300, loud)); m5.push([db([l.reduce((q, y) => q + y[0], 0) / l.length]), S.filter((x) => T(x.start) >= i && T(x.start) < i + 300).reduce((a, x) => a + x.text.length, 0)]); } console.log("5分ごとの音量と文字数", JSON.stringify(m5));
if (rec) { const R = zip(rec), r = J(R, "transcript/transcript.json").segments, k = (x) => x.map((y) => [y.start, y.end, y.text].join("|")); const a = k(S), b = k(r); console.log("復旧用データの発話", r.length, "保存した文書と同じ", a.length === b.length && a.every((x, i) => x === b[i])); }
