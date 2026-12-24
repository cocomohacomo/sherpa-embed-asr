# Dot-source: the default speech model, from python\sherpa_embed_asr\config_schema.json
# (the one place that names it). Sets $AsrModelName and $AsrModelFiles.
$schemaPath = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "python\sherpa_embed_asr\config_schema.json"
$schemaEntries = ([System.IO.File]::ReadAllText($schemaPath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json).entries
function Get-SchemaDefault([string]$Key) {
    $found = @($schemaEntries | Where-Object { $_.key -eq $Key })
    if ($found.Count -ne 1 -or -not $found[0].default) { throw "config_schema.json: no default for $Key" }
    return [string]$found[0].default
}
$AsrModelName = (Get-SchemaDefault "model_dir").Split("/")[-1]
$AsrModelFiles = @("encoder", "decoder", "joiner", "tokens") | ForEach-Object { Get-SchemaDefault $_ }
