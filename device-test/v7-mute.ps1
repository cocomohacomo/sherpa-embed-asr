# read or change mute of the default output. -Set 1 or 0, omit to only read
param([string]$Set = '')
Add-Type -TypeDefinition @'
using System;using System.Runtime.InteropServices;
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface IVol{int a();int b();int c();int d();int e();int f();int GetMasterVolumeLevelScalar(out float v);int h();int i();int j();int k();int SetMute([MarshalAs(UnmanagedType.Bool)]bool m,IntPtr c);int GetMute([MarshalAs(UnmanagedType.Bool)]out bool m);}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface IDev{int Activate(ref Guid id,int ctx,IntPtr p,[MarshalAs(UnmanagedType.IUnknown)]out object o);}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]interface IEnum{int a();int GetDefaultAudioEndpoint(int flow,int role,out IDev d);}
[ComImport,Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]class Enu{}
public class Snd{static IVol V(){IDev d;((IEnum)new Enu()).GetDefaultAudioEndpoint(0,1,out d);var g=typeof(IVol).GUID;object o;d.Activate(ref g,23,IntPtr.Zero,out o);return (IVol)o;}
public static string Get(){bool m;float v;V().GetMute(out m);V().GetMasterVolumeLevelScalar(out v);return "mute="+m+" volume="+v.ToString("0.00");}
public static void Set(bool m){V().SetMute(m,IntPtr.Zero);}}
'@
"before " + [Snd]::Get()
if ($Set -ne '') { [Snd]::Set($Set -eq '1'); "after " + [Snd]::Get() }
