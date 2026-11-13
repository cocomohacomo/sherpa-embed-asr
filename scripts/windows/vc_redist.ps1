# Dot-source: . "$PSScriptRoot\vc_redist.ps1"; Copy-VcRuntime -Dest <folder>
#
# Copies the x64 VC++ runtime DLLs app-locally from the Visual Studio redist folder
# (VC\Redist\MSVC\<version>\x64\Microsoft.VC14x.CRT). Only those files are "Distributable
# Code" under the Visual Studio license terms; copies taken from System32 are not.
# Without Visual Studio nothing is copied and a warning tells the user to install the
# Microsoft Visual C++ Redistributable (x64) instead.

$script:VcRuntimeDlls = @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll")

function Find-VcCrtRedistDir {
    $roots = @()
    if ($env:VCToolsRedistDir) { $roots += $env:VCToolsRedistDir }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $installs = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        foreach ($i in $installs) {
            $msvc = Join-Path $i "VC\Redist\MSVC"
            if (Test-Path $msvc) {
                Get-ChildItem $msvc -Directory |
                    Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' } |
                    Sort-Object { [version]$_.Name } -Descending |
                    ForEach-Object { $roots += $_.FullName }
            }
        }
    }
    foreach ($r in $roots) {
        $crt = Get-ChildItem (Join-Path $r "x64") -Directory -Filter "Microsoft.VC14*.CRT" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($crt -and (Test-Path (Join-Path $crt.FullName "vcruntime140.dll"))) { return $crt.FullName }
    }
    return $null
}

function Copy-VcRuntime {
    param([Parameter(Mandatory = $true)][string]$Dest)
    $crt = Find-VcCrtRedistDir
    if (-not $crt) {
        Write-Warning ("VC++ redist folder not found (Visual Studio with the C++ workload): " +
            "VC++ runtime DLLs not bundled. Users need the Microsoft Visual C++ Redistributable (x64).")
        return $false
    }
    New-Item -ItemType Directory -Force -Path $Dest | Out-Null
    foreach ($dll in $script:VcRuntimeDlls) {
        $src = Join-Path $crt $dll
        if (Test-Path $src) { Copy-Item $src $Dest -Force }
    }
    Write-Host "VC++ runtime from $crt -> $Dest"
    return $true
}
