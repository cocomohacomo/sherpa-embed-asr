param([string]$In,[string]$Out)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media,ContentType=WindowsRuntime]
[void][Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media,ContentType=WindowsRuntime]
$asTask=([System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0].MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$s=New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voices=[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices
$items=ConvertFrom-Json ([IO.File]::ReadAllText($In,[Text.Encoding]::UTF8))
foreach($i in $items){
  $v=$voices|?{$_.Id -like "*$($i.voice)*"}|select -First 1
  if(-not $v){throw "voice $($i.voice)"}
  $s.Voice=$v
  $t=$asTask.Invoke($null,@($s.SynthesizeTextToStreamAsync($i.text))); $t.Wait()
  $r=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($t.Result)
  $f=[IO.File]::Open("$Out\$($i.name).wav",'CreateNew'); $r.CopyTo($f); $f.Close()
}
"tts $($items.Count)"
