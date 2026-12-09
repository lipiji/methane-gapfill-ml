param(
    [string]$ArchiveRoot = "data/FLUXNET_CH4",
    [string]$MetadataPath = "",
    [string]$RunId = "",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $afmArgs = @('run_afm.py', '--smoke', '--data-dir', $ArchiveRoot)
    if ($MetadataPath) { $afmArgs += @('--metadata-path', $MetadataPath) }
    if ($RunId) { $afmArgs += @('--run-id', $RunId) }
    & $Python @afmArgs
    if ($LASTEXITCODE -ne 0) { throw "AFM smoke failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
