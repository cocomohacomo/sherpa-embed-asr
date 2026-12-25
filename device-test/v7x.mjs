// 利用者の録音の音がある部分 (写しから取り出す) をファイルとして認識し、区切りの欠け・重なりを測る。元の文書と録音は読むだけ。本文はログに出さず結果の JSON だけに残す
// node v7x.mjs <zip> <回の名前>。音源は work\live-1225\after-stop の .jrn
import { closeSync, copyFileSync, openSync, readSync, writeFileSync } from "node:fs";
import { R, WD, check, existsSync, finish, importWav, join, launch, mem, notices, readDoc, recognize, saved, step } from "./v7lib.mjs";
const SEC = 2284, SRC = join(R, "work", "live-1225", "voice.wav"), JRN = join(R, "work", "live-1225", "after-stop", "recordings", "recording-1798202128521.jrn");
function extract() { // 2ch 16 kHz f32 のブロック → 16 bit WAV
  const fd = openSync(JRN, "r"), n = SEC * 16000 * 2, b = Buffer.alloc(44 + n * 2), k = Buffer.alloc(20); let p = 32, w = 0; b.write("RIFF", 0, "latin1"); b.writeUInt32LE(36 + n * 2, 4); b.write("WAVEfmt ", 8, "latin1"); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(2, 22); b.writeUInt32LE(16000, 24); b.writeUInt32LE(64000, 28); b.writeUInt16LE(4, 32); b.writeUInt16LE(16, 34); b.write("data", 36, "latin1"); b.writeUInt32LE(n * 2, 40);
  while (w < n) { readSync(fd, k, 0, 20, p); if (k.toString("latin1", 0, 4) !== "BLK1") throw new Error("ブロック " + p); const m = k.readUInt32LE(4) * 2, d = Buffer.alloc(m * 4); readSync(fd, d, 0, m * 4, p + 20); for (let i = 0; i < m && w < n; i++, w++) b.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(d.readFloatLE(i * 4) * 32768))), 44 + w * 2); p += 20 + m * 4; }
  closeSync(fd); writeFileSync(SRC, b, { flag: "wx" });
}
const n = (t) => t.normalize("NFKC").replace(/[\s\p{P}\p{S}]/gu, "");
// 隣の発話どうしで、前の終わりと次の始まりが同じ語 (2 文字以上) になっている数。切れ目で語が重なる形
export const lap = (T) => T.filter((t, i) => { if (!i) return false; const a = n(T[i - 1]), b = n(t); for (let k = Math.min(8, a.length, b.length); k >= 2; k--) if (a.endsWith(b.slice(0, k))) return true; return false; }).length;
// 句点などで終わらない発話 (文の途中で切れた数)
export const cut = (T) => T.filter((t) => !/[。？！?!]$/.test(t.trim())).length;
await step("VOICE", async (r) => {
  if (!existsSync(SRC)) extract(); const wav = join(WD, "voice.wav"), doc = join(WD, "voice.vdoc"); copyFileSync(SRC, wav); await launch(); await importWav(wav, doc); r.sec = await recognize(3600e3); await saved(); r.mem = mem(); const d = readDoc(doc); r.segs = d.segs.map((s) => [s.start, s.end, s.text]); r.notices = await notices();
  const T = d.segs.map((s) => s.text), len = d.segs.map((s) => s.end - s.start); Object.assign(r, { n: T.length, chars: T.join("").length, lap: lap(T), cut: cut(T), speakers: new Set(d.segs.map((s) => s.speaker)).size, medianSec: len.sort((a, b) => a - b)[len.length >> 1], maxSec: Math.max(...len), maxGap: Math.max(0, ...d.segs.map((s, i) => (i ? s.start - d.segs[i - 1].end : 0))), end: d.segs.at(-1)?.end });
  check({ "最後まで文字になる": r.end > 2270, "10 秒を超える抜けがない": r.maxGap < 10, "時刻の順": d.segs.every((s, i) => !i || s.start >= d.segs[i - 1].start) });
});
await finish();
