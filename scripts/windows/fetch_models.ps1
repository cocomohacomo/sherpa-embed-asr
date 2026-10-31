# Download Silero VAD + JA Zipformer INT8 into .\models (D:\DX\asr-sherpa-lfm)
# Prefer curl.exe (Invoke-WebRequest can hang / write 0B on some Windows hosts).
# Prefer Python tarfile for .tar.bz2 (Windows tar often lacks bzip2).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path (Join-Path $Root "CMakeLists.txt"))) {
    $Root = Split-Path -Parent $PSScriptRoot
}
$Models = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $Models | Out-Null
Set-Location $Models

$VadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx"
$AsrUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2"
$AsrDir = "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
$AsrArchive = "$AsrDir.tar.bz2"

function Get-RemoteFile {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$OutFile
    )
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & curl.exe -L --fail --retry 3 --retry-delay 2 -o $OutFile $Uri
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed downloading $Uri (exit $LASTEXITCODE)"
        }
    } else {
        Write-Warning "curl.exe not found; falling back to Invoke-WebRequest"
        Invoke-WebRequest -Uri $Uri -OutFile $OutFile
    }
    if (-not (Test-Path $OutFile) -or ((Get-Item $OutFile).Length -le 0)) {
        throw "Download produced empty file: $OutFile"
    }
}

function Expand-Bz2Archive {
    param(
        [Parameter(Mandatory = $true)][string]$ArchivePath,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    $py = Get-Command python -ErrorAction SilentlyContinue
    if ($py) {
        $archiveEsc = $ArchivePath.Replace("'", "''")
        $destEsc = $Destination.Replace("'", "''")
        $code = @"
import tarfile
tarfile.open(r'$archiveEsc', 'r:bz2').extractall(r'$destEsc')
print('extracted', r'$archiveEsc')
"@
        & python -c $code
        if ($LASTEXITCODE -ne 0) {
            throw "Python tarfile extract failed for $ArchivePath"
        }
        return
    }
    # Fallback: system tar (may fail without bzip2 support)
    tar -xjf $ArchivePath -C $Destination
    if ($LASTEXITCODE -ne 0) {
        throw "tar extract failed for $ArchivePath (install Python or bzip2-capable tar)"
    }
}

if (-not (Test-Path "silero_vad.int8.onnx")) {
    Write-Host "Fetching Silero VAD int8..."
    Get-RemoteFile -Uri $VadUrl -OutFile "silero_vad.int8.onnx"
} else {
    Write-Host "silero_vad.int8.onnx present"
}

if (-not (Test-Path $AsrDir)) {
    Write-Host "Fetching JA Zipformer..."
    if (-not (Test-Path $AsrArchive) -or ((Get-Item $AsrArchive).Length -le 0)) {
        Get-RemoteFile -Uri $AsrUrl -OutFile $AsrArchive
    } else {
        Write-Host "Using existing archive $AsrArchive ($((Get-Item $AsrArchive).Length) bytes)"
    }
    Expand-Bz2Archive -ArchivePath (Join-Path $Models $AsrArchive) -Destination $Models
    if (-not (Test-Path $AsrDir)) {
        throw "Extract finished but $AsrDir is missing"
    }
    Remove-Item $AsrArchive -ErrorAction SilentlyContinue
} else {
    Write-Host "$AsrDir present"
}

# Phase 7: speaker embedding is opt-in ($env:ASR_FETCH_EMBEDDING = '1').
# Override URL with $env:ASR_EMB_URL. Fingerprint fallback if missing.
$EmbUrl = if ($env:ASR_EMB_URL) {
    $env:ASR_EMB_URL
} else {
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
}
$EmbName = Split-Path -Leaf $EmbUrl
$FetchEmb = ($env:ASR_FETCH_EMBEDDING -eq '1') -or
    ($env:ASR_FETCH_EMBEDDING -eq 'true') -or
    ($env:ASR_FETCH_EMBEDDING -eq 'yes')
if ($FetchEmb) {
    if (-not (Test-Path $EmbName)) {
        Write-Host "Fetching speaker embedding (opt-in) $EmbName..."
        Get-RemoteFile -Uri $EmbUrl -OutFile $EmbName
    } else {
        Write-Host "$EmbName present"
    }
} else {
    if (Test-Path $EmbName) {
        Write-Host "$EmbName present (opt-in; left as-is)"
    } else {
        Write-Host "Skipping speaker embedding (set `$env:ASR_FETCH_EMBEDDING='1' to fetch $EmbName)"
    }
}

# Phase 12: pyannote segmentation-3.0 (MIT, ~7 MB) -> overlap + aizuchi.
# Runs in pure NumPy (no pip onnxruntime). Fetched with the embedding.
$SegDir = "sherpa-onnx-pyannote-segmentation-3-0"
$SegUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$SegDir.tar.bz2"
$FetchSeg = if ($env:ASR_FETCH_SEGMENTATION) {
    ($env:ASR_FETCH_SEGMENTATION -eq '1') -or ($env:ASR_FETCH_SEGMENTATION -eq 'true') -or ($env:ASR_FETCH_SEGMENTATION -eq 'yes')
} else { $FetchEmb }
if ($FetchSeg) {
    if (-not (Test-Path (Join-Path $SegDir "model.onnx"))) {
        Write-Host "Fetching pyannote segmentation-3.0 (overlap/aizuchi)..."
        Get-RemoteFile -Uri $SegUrl -OutFile "$SegDir.tar.bz2"
        Expand-Bz2Archive -ArchivePath (Join-Path $Models "$SegDir.tar.bz2") -Destination $Models
        Remove-Item "$SegDir.tar.bz2"
    } else {
        Write-Host "$SegDir present"
    }
} else {
    Write-Host "Skipping segmentation (set `$env:ASR_FETCH_SEGMENTATION='1'; overlap/aizuchi off without it)"
}

# Phase 10: community-1 diarization ONNX (opt-in; product default remains embedding).
$FetchC1 = ($env:ASR_FETCH_COMMUNITY1 -eq '1') -or
    ($env:ASR_FETCH_COMMUNITY1 -eq 'true') -or
    ($env:ASR_FETCH_COMMUNITY1 -eq 'yes')
$C1Dir = Join-Path $Models "diarization"
$C1Seg = Join-Path $C1Dir "segmentation-community-1.onnx"
if ($FetchC1) {
    Write-Host "Fetching community-1 diarization models (opt-in)..."
    $Py = if ($env:PYTHON) { $env:PYTHON } else { "C:\py311\python.exe" }
    $env:PYTHONPATH = (Join-Path $Root "python") +
        $(if ($env:PYTHONPATH) { ";" + $env:PYTHONPATH } else { "" })
    & $Py -c "from asr_sherpa_lfm.community1 import fetch_community1_models; print(fetch_community1_models(r'$C1Dir'))"
    if ($LASTEXITCODE -ne 0) { throw "community-1 fetch failed" }
} else {
    if (Test-Path $C1Seg) {
        Write-Host "community-1 models present (opt-in; left as-is)"
    } else {
        Write-Host "Skipping community-1 (set `$env:ASR_FETCH_COMMUNITY1='1' to fetch models/diarization)"
    }
}

Write-Host "Models ready under $Models"
Get-ChildItem $Models
