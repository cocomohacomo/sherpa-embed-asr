// 日本語の読み上げ音声 (Windows の音声合成、4 声) から試験用の音声を作る。既存ファイルは上書きしない。
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync, openSync, writeSync, closeSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
const R = dirname(fileURLToPath(import.meta.url)), A = join(R, "audio7b"), P = join(A, "parts");
mkdirSync(A); mkdirSync(P);
const T = [
  ["Ichiro", "それでは定例会議を始めます。今日の議題は、来月の新製品の発表会についてです。会場と日程、それから担当者の分担を決めたいと思います。"],
  ["Ayumi", "会場は駅の近くのホールを予約しました。百五十人まで入れるので、今回の規模にはちょうどよいと思います。"],
  ["Haruka", "日程についてですが、お客様から金曜日の午後がよいという声が多くありました。二十日の午後二時からではいかがでしょうか。"],
  ["Ichiro", "わかりました。では二十日の午後二時で進めましょう。資料の準備は、いつまでに終わりますか。"],
  ["Ayumi", "資料は十五日までに完成させる予定です。写真の撮影が明日終わるので、そのあとで印刷会社に送ります。"],
  ["Haruka", "受付の人数が少し心配です。前回は入り口で長い列ができてしまったので、今回は三人増やしたいと考えています。"],
  ["Ichiro", "よい考えだと思います。予算の中に入るかどうか、経理の担当者に確認しておいてください。"],
  ["Ayumi", "はい、今日中に連絡して、結果を皆さんにメールでお知らせします。"],
  ["Haruka", "最後にもう一つだけ、アンケートの内容を見直したいので、来週の月曜日に短い打ち合わせをお願いします。"],
  ["Ichiro", "それでは来週の月曜日、午前十時に集まりましょう。本日の会議はこれで終わります。お疲れさまでした。"],
];
const V = [["Ichiro", "私は毎朝六時に起きて、近くの公園を三十分ほど歩いています。季節ごとに花が変わるので、とても楽しみです。冬は寒いですが、空気が澄んでいて気持ちがよいです。"],
  ["Ichiro", "先週の日曜日は、家族と一緒に海へ出かけました。天気がよくて、遠くの島までよく見えました。昼ごはんには新鮮な魚を食べて、夕方に帰りました。"],
  ["Haruka", "図書館で借りた本を読み終えたので、明日返しに行く予定です。次は歴史の本を借りようと思っています。おすすめがあれば教えてください。"]];
const items = [...T.map(([voice, text], i) => ({ name: "t" + i, voice, text })), ...V.map(([voice, text], i) => ({ name: "v" + i, voice, text }))];
const list = join(A, "tts.json"); writeFileSync(list, JSON.stringify(items), { flag: "wx" });
const r = spawnSync("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", join(R, "v7tts.ps1"), list, P], { encoding: "utf8", windowsHide: true, timeout: 300000 });
console.log((r.stdout + r.stderr).trim()); if (r.status !== 0) process.exit(1);
const RATE = 16000;
function pcm(f) { // 16 kHz モノラル 16bit に揃える
  const b = readFileSync(f); let p = 12, rate, ch, d;
  while (p + 8 <= b.length) { const id = b.toString("latin1", p, p + 4), n = b.readUInt32LE(p + 4); if (id === "fmt ") { ch = b.readUInt16LE(p + 10); rate = b.readUInt32LE(p + 12); if (b.readUInt16LE(p + 22) !== 16) throw new Error("16bit ではない " + f); } if (id === "data") { d = b.subarray(p + 8, Math.min(b.length, p + 8 + n)); break; } p += 8 + n + (n % 2); }
  const n = Math.floor(d.length / 2 / ch), s = new Float32Array(n); for (let i = 0; i < n; i++) s[i] = d.readInt16LE(i * 2 * ch);
  let e = n; while (e > 1 && Math.abs(s[e - 1]) < 150) e--; let b0 = 0; while (b0 < e && Math.abs(s[b0]) < 150) b0++; // 前後の無音を落とす
  const t = s.subarray(b0, e), m = Math.round(t.length * RATE / rate), o = new Int16Array(m);
  for (let i = 0; i < m; i++) { const x = i * rate / RATE, k = Math.floor(x); o[i] = Math.round((t[k] ?? 0) * (1 - (x - k)) + (t[k + 1] ?? 0) * (x - k)); }
  return o;
}
const head = (bytes, rate, ch) => { const h = Buffer.alloc(44); h.write("RIFF", 0, "latin1"); h.writeUInt32LE(36 + bytes, 4); h.write("WAVEfmt ", 8, "latin1"); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(ch, 22); h.writeUInt32LE(rate, 24); h.writeUInt32LE(rate * ch * 2, 28); h.writeUInt16LE(ch * 2, 32); h.writeUInt16LE(16, 34); h.write("data", 36, "latin1"); h.writeUInt32LE(bytes, 40); return h; };
const buf = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength), sil = (s) => new Int16Array(Math.round(s * RATE));
function save(name, parts, loops = 1) { const one = Buffer.concat(parts.map(buf)), f = openSync(join(A, name), "wx"); writeSync(f, head(one.length * loops, RATE, 1)); for (let i = 0; i < loops; i++) writeSync(f, one); closeSync(f); return one.length * loops / 2 / RATE; }
const t = T.map((_, i) => pcm(join(P, `t${i}.wav`))), v = V.map((_, i) => pcm(join(P, `v${i}.wav`)));
let at = 0.5; const turns = [], conv = [sil(0.5)];
t.forEach((x, i) => { turns.push({ voice: T[i][0], start: +at.toFixed(3), end: +(at + x.length / RATE).toFixed(3), text: T[i][1] }); conv.push(x); at += x.length / RATE; if (i < t.length - 1) { conv.push(sil(0.9)); at += 0.9; } });
const meta = { turns, convSec: save("conv.wav", conv) }; // 最後は話し声で終わる
const loop = [...conv, sil(1)], loopSec = meta.convSec + 1;
meta.loopSec = loopSec; meta.hourLoops = Math.ceil(3600 / loopSec); meta.hourSec = save("hour.wav", loop, meta.hourLoops);
save("quiet.wav", [Int16Array.from(Buffer.alloc(0)), ...loop.map((a) => Int16Array.from(a, (x) => Math.round(x * 0.1)))]); // 録音用の小さい音 (-20 dB)
meta.vpA = save("vp-a.wav", [sil(0.3), v[0], sil(0.5)]); meta.vpB = save("vp-b.wav", [sil(0.3), v[1], sil(1), v[2], sil(0.5)]);
for (let i = 0; i < 6; i++) save(`batch-${i + 1}.wav`, [sil(0.3), t[i], sil(0.6), t[i + 1], sil(0.3)]);
{ const L = t[0], Rr = t[1], n = L.length + Rr.length + 16000, st = new Int16Array(n * 2); L.forEach((x, i) => { st[i * 2] = x; }); Rr.forEach((x, i) => { st[(L.length + 16000 + i) * 2 + 1] = x; }); const b = buf(st), f = openSync(join(A, "stereo.wav"), "wx"); writeSync(f, head(b.length, RATE, 2)); writeSync(f, b); closeSync(f); }
writeFileSync(join(A, "meta.json"), JSON.stringify(meta, null, 1), { flag: "wx" }); console.log(JSON.stringify({ ...meta, turns: turns.map((x) => [x.voice, x.start, x.end]) }));
