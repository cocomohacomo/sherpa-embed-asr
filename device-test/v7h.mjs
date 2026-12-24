// 小数の表記 (ライブラリ f41152c の句読点の見直し): 「3.5」の半角の小数点が全角や句点にならず、そのまま残ること
// 使い方: node v7h.mjs <zip フォルダー> <回の名前>。音声は Windows の読み上げで作る
import { WD, check, click, finish, importWav, join, launch, ps, readDoc, recognize, saved, step, existsSync } from "./v7lib.mjs";
const LINES = ["今年の売り上げは、去年より3.5パーセント増えました。", "平均の気温は、12.8度でした。", "新しい版の番号は、2.0です。", "長さは1.25メートル、重さは0.5キログラムです。", "会議は、10時に始まります。"];
await step("DECIMAL", async (r) => {
  const wav = join(WD, "decimal.wav"), doc = join(WD, "decimal.vdoc");
  r.voice = ps(`Add-Type -AssemblyName System.Speech;$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;$v=$s.GetInstalledVoices()|?{$_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'ja-JP'}|select -First 1;$s.SelectVoice($v.VoiceInfo.Name);$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);$s.SetOutputToWaveFile($env:W,$f);$env:T -split '\\|'|%{$s.Speak($_);$b=New-Object System.Speech.Synthesis.PromptBuilder;$b.AppendBreak([TimeSpan]::FromSeconds(1.2));$s.Speak($b)};$s.Dispose();$v.VoiceInfo.Name`, { W: wav, T: LINES.join("|") });
  check({ "音声を作れた": existsSync(wav) }); await launch(); await importWav(wav, doc); await recognize(300000); await saved(); const t = readDoc(doc).segs.map((s) => s.text); r.texts = t; const all = t.join("\n");
  r.good = all.match(/\d+\.\d+/g) ?? []; r.bad = all.match(/\d\s*[．。・、]\s*\d|\d\.\s+\d|\d\s+\.\d/g) ?? [];
  check({ "半角の小数が残る": r.good.length >= 3, "全角や句点になった小数が無い": r.bad.length === 0, "文の終わりの句点は付く": t.some((x) => /[。]$/.test(x)) });
});
await finish();
