// 起動の計測。node v7s.mjs <zip フォルダー名> <回の名前> [回数(既定 7)]
// 1 回目は展開直後の初回として分ける。文書は作っても保存しない。終わらせるのは自分が起動した pid だけ。
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
const N = Number(process.argv[4] ?? 7); process.argv.length = 4;
const { R, launch, pid, ev, ready, seen, click, until, close, say, res, save, sleep, logLines, step, check, finish, mem } = await import("./v7lib.mjs");
const TAG = process.argv[3], SHOTS = join(R, "shots", TAG); mkdirSync(SHOTS, { recursive: true });

// 窓が見えた時刻を 10 ms ごとに調べる (起動中の小さな窓と主の窓)。小さな窓は 1 枚だけ、その範囲だけを撮る。
const WATCH = `[Console]::OutputEncoding=[Text.Encoding]::UTF8;Add-Type -AssemblyName System.Drawing;Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;using System.Text;using System.Threading;using System.Drawing;using System.Runtime.InteropServices;
public class S{public delegate bool P(IntPtr h,IntPtr l);[StructLayout(LayoutKind.Sequential)]public struct RC{public int l,t,r,b;}
[DllImport("user32.dll")]static extern bool EnumWindows(P p,IntPtr l);[DllImport("user32.dll")]static extern uint GetWindowThreadProcessId(IntPtr h,out uint p);
[DllImport("user32.dll",CharSet=CharSet.Unicode)]static extern int GetClassName(IntPtr h,StringBuilder s,int n);[DllImport("user32.dll",CharSet=CharSet.Unicode)]static extern int GetWindowText(IntPtr h,StringBuilder s,int n);
[DllImport("user32.dll")]static extern bool IsWindowVisible(IntPtr h);[DllImport("user32.dll")]static extern bool GetWindowRect(IntPtr h,out RC r);[DllImport("user32.dll")]public static extern bool SetProcessDPIAware();
static long Now(){return (DateTime.UtcNow.Ticks-621355968000000000L)/10000;}
public static string Go(uint pid,string png){long s0=0,s1=0,m0=0,end=Now()+60000;bool shot=false;RC rc=new RC();
while(Now()<end){bool splash=false;long n=Now();EnumWindows((h,l)=>{uint p;GetWindowThreadProcessId(h,out p);if(p!=pid||!IsWindowVisible(h))return true;var c=new StringBuilder(200);GetClassName(h,c,200);var t=new StringBuilder(200);GetWindowText(h,t,200);
if(c.ToString()=="VDocStartupSplash"){splash=true;GetWindowRect(h,out rc);}else if(t.ToString()=="VDoc Studio"&&m0==0)m0=n;return true;},IntPtr.Zero);
if(splash&&s0==0)s0=n;if(s0!=0&&!splash&&s1==0)s1=n;
if(splash&&!shot&&n-s0>250){shot=true;try{using(var b=new Bitmap(rc.r-rc.l,rc.b-rc.t)){using(var g=Graphics.FromImage(b))g.CopyFromScreen(rc.l,rc.t,0,0,b.Size);b.Save(png);}}catch{}}
if(m0!=0&&!splash&&n-m0>400)break;Thread.Sleep(10);}return s0+" "+s1+" "+m0;}}
'@;[void][S]::SetProcessDPIAware();[Console]::Out.WriteLine('READY');$p=[uint32][Console]::In.ReadLine();[Console]::Out.WriteLine('R '+[S]::Go($p,$env:SPLASH_PNG))`;
async function watcher(png) {
  const c = spawn("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", Buffer.from(WATCH, "utf16le").toString("base64")], { windowsHide: true, stdio: ["pipe", "pipe", "pipe"], env: { ...process.env, SPLASH_PNG: png } });
  let out = "", err = "", gone = false; c.stdout.on("data", (d) => (out += d)); c.stderr.on("data", (d) => (err += d)); c.on("exit", () => (gone = true));
  const wait = async (re, ms) => { const end = Date.now() + ms; for (;;) { const m = out.match(re); if (m) return m; if (gone || Date.now() > end) throw new Error("窓の監視: " + (err || out).slice(0, 400)); await sleep(20); } };
  await wait(/READY/, 40000); return { go: (p) => c.stdin.write(p + "\n"), result: async () => (await wait(/R (\d+) (\d+) (\d+)/, 70000)).slice(1).map(Number), stop: () => { if (!gone) c.kill(); } };
}

const rows = (res.rows = []);
const med = (k, a) => { const v = a.map((x) => x[k]).filter((x) => x != null).sort((x, y) => x - y); return v.length ? v[v.length >> 1] : null; };
await step("START", async (r) => {
  for (let i = 0; i < N; i++) {
    const w = await watcher(join(SHOTS, `splash-${i}.png`)), before = logLines().length;
    try {
      const old = pid(), t0 = Date.now(), started = launch(); started.catch(() => {}); while (pid() === old) { if (Date.now() - t0 > 60000) throw new Error("起動できない"); await sleep(2); } const spawned = Date.now(); w.go(pid()); await started;
      // 画面の側の時刻 (timeOrigin は壁時計) から逆算するので、接続の待ちは入らない。
      const page = await ev(`(()=>{const o=performance.timeOrigin,n=performance.getEntriesByType('navigation')[0],p=performance.getEntriesByName('first-contentful-paint')[0];return {nav:o,load:o+(n?.loadEventEnd||0),paint:p?o+p.startTime:null}})()`);
      await until(async () => !(await seen("読み込んでいます…")) && (await seen("ファイルから作る")), 60000, "ホームの中身", 30); const data = Date.now();
      await click("新規作成"); await ready("録音のミニウィンドウを開く", 30000); await until(async () => !(await seen("認識の準備中")), 90000, "音声認識の準備", 30); const engine = Date.now();
      const [s0, s1, m0] = await w.result(), at = (t) => (t ? Math.round(t - spawned) : null);
      const row = { n: i, splash: at(s0), splashGone: at(s1), window: at(m0), nav: at(page.nav), load: at(page.load), paint: at(page.paint), data: at(data), engine: at(engine), spawnLag: spawned - t0, mem: mem(), log: logLines().slice(before).filter((x) => x.includes("起動の時間")).map((x) => x.replace(/^.*起動の時間: /, "")) };
      rows.push(row); say(row); save();
    } finally { w.stop(); }
    // 前の回の pid が残らないよう、閉じてから次へ。
    say("閉じた", await close()); await sleep(2500);
  }
  const warm = rows.slice(1); r.first = rows[0]; r.median = Object.fromEntries(["splash", "splashGone", "window", "nav", "load", "paint", "data", "engine"].map((k) => [k, med(k, warm)])); say("中央値 (2回目以降)", r.median);
  check({ 全部の回が終わった: rows.length === N, 起動中の窓は残らない: rows.every((x) => !x.splash || x.splashGone) });
});
await finish();
