param(
    [string]$DataDir = "data",
    [string]$RunId = "",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $afmArgs = @('run_afm.py', '--smoke', '--data-dir', $DataDir)
    if ($RunId) { $afmArgs += @('--run-id', $RunId) }
    & $Python @afmArgs
    if ($LASTEXITCODE -ne 0) { throw "AFM smoke failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
