# 利用者の録音 (インストール版) を UI オートメーションで止めて保存する。画面の本文は出力しない。強制終了・上書きはしない
# state | stop | save <新しい.vdoc> | events | tone | mon <csv>
param([string]$Act, [string]$Arg)
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'; $app = Get-Process desktop-asr -EA Stop | Select-Object -First 1
$D = "$env:LOCALAPPDATA\app.desktop-asr.desktop"
function Now { (Get-Date).ToString('HH:mm:ss.f') }
if ($Act -in 'state', 'stop', 'save') {
  Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
  $AE = [Windows.Automation.AutomationElement]; $T = [Windows.Automation.TreeScope]; $PC = [Windows.Automation.PropertyCondition]
  function Buttons { $r = $AE::FromHandle($app.MainWindowHandle); $c = New-Object Windows.Automation.PropertyCondition($AE::ControlTypeProperty, [Windows.Automation.ControlType]::Button); $r.FindAll($T::Descendants, $c) }
  function Btn($re) { for ($i = 0; $i -lt 40; $i++) { $b = @(Buttons | Where-Object { $_.Current.Name -match $re }); if ($b.Count) { return $b[0] }; Start-Sleep -Milliseconds 300 }; return $null }
  function Press($e) { $o = $null # 押した状態を持つボタン (録音) は Toggle になる
    if ($e.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$o)) { $o.Invoke() } elseif ($e.TryGetCurrentPattern([Windows.Automation.TogglePattern]::Pattern, [ref]$o)) { $o.Toggle() } else { "STOP 押せない: $(($e.GetSupportedPatterns() | ForEach-Object ProgrammaticName) -join ',')"; exit 2 } }
  function Title { $app.Refresh(); $app.MainWindowTitle }
}
switch ($Act) {
  'state' {
    "title: $(Title) responding $($app.Responding) MB $([int]($app.PrivateMemorySize64/1MB))"
    Buttons | ForEach-Object { $_.Current } | Where-Object { $_.Name -match '録音|保存|文字起こし|復旧|閉じる' } | ForEach-Object { "$($_.Name.Substring(0,[Math]::Min(60,$_.Name.Length))) enabled=$($_.IsEnabled)" }
  }
  'stop' {
    $b = Btn '^録音を止める'; if (!$b) { 'STOP 録音を止めるボタンが無い'; exit 2 }
    $w = [Diagnostics.Stopwatch]::StartNew(); "$(Now) 止める: $(Title)"; Press $b
    while ((Title) -match '録音中' -and $w.Elapsed.TotalSeconds -lt 90) { Start-Sleep -Milliseconds 100 }
    "$(Now) 録音中の表示が消えるまで $($w.ElapsedMilliseconds) ms: $(Title)"
  }
  'save' {
    if (!$Arg.EndsWith('.vdoc') -or (Test-Path -LiteralPath $Arg)) { "STOP 保存先が不正か既にある $Arg"; exit 2 }
    function Dlg { # 前に出したままの画面があればそれを使う
      $c = New-Object Windows.Automation.AndCondition((New-Object Windows.Automation.PropertyCondition($AE::ProcessIdProperty, $app.Id)), (New-Object Windows.Automation.PropertyCondition($AE::ClassNameProperty, '#32770')))
      $x = $AE::RootElement.FindFirst($T::Children, $c); if (!$x) { $x = $AE::FromHandle($app.MainWindowHandle).FindFirst($T::Children, $c) }; $x }
    $dlg = Dlg
    if (!$dlg) {
      $b = Btn '^保存（'; if (!$b -or !$b.Current.IsEnabled) { 'STOP 保存ボタンが無いか押せない'; exit 2 }; Press $b
      for ($i = 0; $i -lt 100 -and !$dlg; $i++) { Start-Sleep -Milliseconds 200; $dlg = Dlg }
    }
    if (!$dlg) { 'STOP 保存先の画面が出ない'; exit 2 }
    "$(Now) 画面: $($dlg.Current.Name)"
    Add-Type -TypeDefinition @'
using System;using System.Text;using System.Collections.Generic;using System.Runtime.InteropServices;
public class DW{delegate bool CB(IntPtr h,IntPtr l);[DllImport("user32.dll")]static extern bool EnumChildWindows(IntPtr h,CB c,IntPtr l);[DllImport("user32.dll",CharSet=CharSet.Unicode)]static extern int GetClassName(IntPtr h,StringBuilder s,int n);[DllImport("user32.dll")]static extern int GetDlgCtrlID(IntPtr h);[DllImport("user32.dll")]static extern bool IsWindowVisible(IntPtr h);[DllImport("user32.dll")]static extern IntPtr GetParent(IntPtr h);
[DllImport("user32.dll",CharSet=CharSet.Unicode)]static extern IntPtr SendMessage(IntPtr h,int m,IntPtr w,string l);[DllImport("user32.dll",CharSet=CharSet.Unicode)]static extern IntPtr SendMessage(IntPtr h,int m,IntPtr w,StringBuilder l);[DllImport("user32.dll")]static extern bool PostMessage(IntPtr h,int m,IntPtr w,IntPtr l);
public static string Cls(IntPtr h){var s=new StringBuilder(256);GetClassName(h,s,256);return s.ToString();}
public static List<string> All(IntPtr d){var r=new List<string>();EnumChildWindows(d,(h,l)=>{r.Add(h.ToInt64()+"|"+Cls(h)+"|"+GetDlgCtrlID(h)+"|"+IsWindowVisible(h)+"|"+Cls(GetParent(h)));return true;},IntPtr.Zero);return r;}
public static string Set(long h,string t){SendMessage((IntPtr)h,0xC,IntPtr.Zero,t);var s=new StringBuilder(1000);SendMessage((IntPtr)h,0xD,(IntPtr)1000,s);return s.ToString();}
public static void Click(long h){PostMessage((IntPtr)h,0xF5,IntPtr.Zero,IntPtr.Zero);}}
'@
    $all = @([DW]::All([IntPtr]$dlg.Current.NativeWindowHandle))
    $e = @($all | Where-Object { $_ -match '^\d+\|Edit\|\d+\|True\|ComboBox$' }); $k = @($all | Where-Object { $_ -match '^\d+\|Button\|1\|True\|' })
    if ($e.Count -ne 1 -or $k.Count -ne 1) { "STOP 欄 $($e.Count) ボタン $($k.Count)"; $all; exit 2 }
    $got = [DW]::Set([long]($e[0] -split '\|')[0], $Arg); if ($got -ne $Arg) { "STOP ファイル名を入れられない"; exit 2 }; Start-Sleep -Milliseconds 500
    $w = [Diagnostics.Stopwatch]::StartNew(); "$(Now) 保存を開始"; [DW]::Click([long]($k[0] -split '\|')[0])
    while ($w.Elapsed.TotalSeconds -lt 540) { Start-Sleep -Milliseconds 250; if ((Get-Item -LiteralPath $Arg -EA 0).Length -gt 0) { break } }
    "$(Now) ファイルが現れるまで $([Math]::Round($w.Elapsed.TotalSeconds,1)) 秒 存在 $(Test-Path -LiteralPath $Arg)"; Start-Sleep 5
    "$(Now) $(Title)"; Get-Item -LiteralPath $Arg -EA 0 | Select-Object Length, LastWriteTime | Format-Table
  }
  'mon' { # 1 秒ごとのメモリ・CPU。アプリが終わるか 90 分で止まる
    for ($i = 0; $i -lt 5400 -and !$app.HasExited; $i++) { $app.Refresh(); Add-Content -LiteralPath $Arg -Encoding UTF8 -Value "$(Now),$([int]($app.PrivateMemorySize64/1MB)),$([int]($app.WorkingSet64/1MB)),$([Math]::Round($app.CPU,1)),$($app.Responding)"; Start-Sleep 1 }
  }
  'events' {
    foreach ($p in @(@('2026-12-25 21:30', '2026-12-25 21:50'), @('2026-12-25 22:05', '2026-12-25 22:25'))) {
      "== $($p[0])"; Get-WinEvent -ListLog 'System', 'Microsoft-Windows-Kernel-PnP/Configuration', 'Microsoft-Windows-Kernel-PnP/Device Configuration', 'Microsoft-Windows-Audio/Operational', 'Microsoft-Windows-Audio/CaptureMonitor', 'Microsoft-Windows-Audio/PlaybackManager', 'Microsoft-Windows-UserPnp/DeviceInstall', 'Microsoft-Windows-TerminalServices-LocalSessionManager/Operational' -EA 0 | ForEach-Object { Get-WinEvent -FilterHashtable @{LogName = $_.LogName; StartTime = $p[0]; EndTime = $p[1] } -EA 0 } | Sort-Object TimeCreated | Select-Object -First 40 | ForEach-Object { "$($_.TimeCreated.ToString('HH:mm:ss')) $($_.ProviderName) $($_.Id) $((($_.Message -split "`n")[0]).Trim())" }
    }
    Add-Type -TypeDefinition @'
using System;using System.Runtime.InteropServices;
[ComImport,Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]class En{}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface IEn{int Enum(int f,int m,out ICol c);int Def(int f,int r,out IDev d);}
[Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface ICol{int Count(out int n);int Item(int i,out IDev d);}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface IDev{int Act(ref Guid g,int c,IntPtr p,[MarshalAs(UnmanagedType.IUnknown)]out object o);int Open(int a,out IntPtr s);int Id([MarshalAs(UnmanagedType.LPWStr)]out string s);}
[Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface IMgr{int A(IntPtr a,int b,out IntPtr c);int B(IntPtr a,int b,out IntPtr c);int Enum(out ISE e);}
[Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface ISE{int Count(out int n);int Get(int i,[MarshalAs(UnmanagedType.IUnknown)]out object s);}
[Guid("BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface ISC{int State(out int s);int a(out IntPtr p);int b(IntPtr p,IntPtr g);int c(out IntPtr p);int d(IntPtr p,IntPtr g);int e(out Guid g);int f(IntPtr p,IntPtr g);int g(IntPtr p);int h(IntPtr p);int i(out IntPtr p);int j(out IntPtr p);int Pid(out int p);}
public class SS{public static string Go(){var e=(IEn)new En();ICol c;IDev d;string def,id,r="";e.Def(0,0,out d);d.Id(out def);e.Enum(0,1,out c);int n;c.Count(out n);for(int i=0;i<n;i++){c.Item(i,out d);d.Id(out id);r+="output "+id+(id==def?" DEFAULT":"")+"\n";Guid g=typeof(IMgr).GUID;object o;d.Act(ref g,23,IntPtr.Zero,out o);ISE s;((IMgr)o).Enum(out s);int m;s.Count(out m);for(int k=0;k<m;k++){object q;s.Get(k,out q);var x=(ISC)q;int st,pid;x.State(out st);x.Pid(out pid);string nm="?";try{nm=System.Diagnostics.Process.GetProcessById(pid).ProcessName;}catch{}r+="  session "+nm+" state="+(st==1?"active":st==0?"inactive":"expired")+"\n";}}return r;}}
'@
    [SS]::Go()
    Get-PnpDevice -Class AudioEndpoint -Status OK -EA 0 | ForEach-Object { "$($_.FriendlyName) $($_.InstanceId)" }
    Get-Process | Where-Object { $_.MainWindowTitle -match 'YouTube' } | ForEach-Object { "YouTube の窓あり: $($_.ProcessName) 開始 $($_.StartTime)" }
  }
  'tone' { # 聞こえない大きさ (-80 dBFS) の音を 6 秒流し、録音に届くかを見る
    $n = 48000 * 6; $m = New-Object IO.MemoryStream; $w = New-Object IO.BinaryWriter($m)
    $w.Write([Text.Encoding]::ASCII.GetBytes('RIFF')); $w.Write([int](36 + $n * 2)); $w.Write([Text.Encoding]::ASCII.GetBytes('WAVEfmt ')); $w.Write([int]16); $w.Write([int16]1); $w.Write([int16]1); $w.Write([int]48000); $w.Write([int]96000); $w.Write([int16]2); $w.Write([int16]16); $w.Write([Text.Encoding]::ASCII.GetBytes('data')); $w.Write([int]($n * 2))
    for ($i = 0; $i -lt $n; $i++) { $w.Write([int16][Math]::Round(3 * [Math]::Sin(2 * [Math]::PI * 440 * $i / 48000))) }
    $m.Position = 0; "$(Now) 流す"; $p = New-Object Media.SoundPlayer $m; $p.PlaySync(); "$(Now) 終わり"; Start-Sleep 2
    $f = Get-ChildItem "$D\recordings\*.jrn" | Sort-Object LastWriteTime | Select-Object -Last 1
    node -e "const f=require('fs'),h=f.openSync(process.argv[1],'r'),L=f.fstatSync(h).size,N=20*128000,B=Buffer.alloc(N),o=32+Math.floor((L-32-N)/4)*4;f.readSync(h,B,0,N,o);const k=new Set();let q=0;while((q=B.indexOf('BLK1',q))>=0){for(let i=0;i<20;i+=4)k.add(q+i);q+=20}const r=[];for(let s=0;s<20;s++){let z=0,m=0;for(let i=s*128000;i<(s+1)*128000;i+=4)if(!k.has(i)){const v=B.readFloatLE(i);if(v!==0)z++;if(Math.abs(v)<=1.5)m=Math.max(m,Math.abs(v))}r.push(z+':'+m.toExponential(1))}console.log('最後の20秒 (1秒ごとの 0 でない数:最大)',r.join(' '))" $f.FullName
  }
}
