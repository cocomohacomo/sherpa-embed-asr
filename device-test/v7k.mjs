// 発話を開始秒つきで出す (質の評価用)。node v7k.mjs <doc.vdoc> <from> <to>
import { readDoc } from "./v7lib.mjs";
const [f, a, b] = process.argv.slice(2), d = readDoc(f), S = d.json['transcript/transcript.json'].segments, k = {}; for (const s of S) for (const x of s.speakers ?? []) k[x.speaker] = (k[x.speaker] ?? 0) + 1;
console.log('話者ごとの発話数', Object.values(k).sort((x, y) => y - x).join(','), '項目', Object.keys(S[0]).join(',')); for (const s of d.segs) if (s.start >= +a && s.start < +b) console.log(s.start.toFixed(1) + '-' + s.end.toFixed(1), s.text);
