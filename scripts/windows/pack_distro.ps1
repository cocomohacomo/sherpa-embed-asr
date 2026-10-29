# Stage 配布セット under dist\asr-sherpa-lfm for D:\DX\asr-sherpa-lfm consumers.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Out = Join-Path $Root "dist\asr-sherpa-lfm"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force -Path @(
    "$Out\bin", "$Out\include", "$Out\configs", "$Out\python",
    "$Out\benchmark", "$Out\docs", "$Out\scripts", "$Out\models", "$Out\licenses"
) | Out-Null

Copy-Item -Recurse "$Root\include\asr_sherpa_lfm" "$Out\include\"
Copy-Item -Recurse "$Root\configs\*" "$Out\configs\"
Copy-Item -Recurse "$Root\python\*" "$Out\python\"
Copy-Item -Recurse "$Root\benchmark\*" "$Out\benchmark\"
Copy-Item -Recurse "$Root\docs\*" "$Out\docs\"
Copy-Item -Recurse "$Root\scripts\*" "$Out\scripts\"
Copy-Item "$Root\README.md" "$Out\"
if (Test-Path "$Root\benchmark\licenses") {
    Copy-Item -Recurse "$Root\benchmark\licenses\*" "$Out\licenses\"
}
if (Test-Path "$Root\benchmark\launchers") {
    Copy-Item "$Root\benchmark\launchers\*.cmd" "$Out\"
}
"Run scripts\windows\fetch_models.ps1 before benchmark. No CC BY-NC samples." |
    Set-Content "$Out\models\FETCH_ME.txt"

Write-Host "Distro staged at $Out"
Write-Host "Launch: .\asr-bench.cmd  or  python .\benchmark\asr_bench.py --console"
Get-ChildItem $Out | Select-Object Name
