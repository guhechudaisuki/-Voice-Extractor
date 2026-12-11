param([switch]$InstallPyInstaller, [string]$GptRoot)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'build_launcher.ps1') -InstallPyInstaller:$InstallPyInstaller -GptRoot $GptRoot
$taskRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Copy-Item -LiteralPath (Join-Path $taskRoot 'README.md') -Destination (Join-Path $taskRoot 'dist\README.md') -Force
foreach ($taskRole in @('char', 'va')) {
    $taskModelName = "anime_speaker_${taskRole}_ecapa.onnx"
    Copy-Item -LiteralPath (Join-Path $taskRoot "models\anime-speaker-$taskRole\$taskModelName") -Destination (Join-Path $taskRoot "dist\$taskModelName") -Force
}
$legacySums = Join-Path $taskRoot 'dist\SHA256SUMS.txt'
if (Test-Path -LiteralPath $legacySums) {
    Remove-Item -LiteralPath $legacySums -Force
}
Write-Host 'Release v1.3.0 artifacts are ready in dist.'
