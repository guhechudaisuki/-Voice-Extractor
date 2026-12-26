param([switch]$InstallPyInstaller, [string]$GptRoot, [switch]$SkipTests)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'build_launcher.ps1') -InstallPyInstaller:$InstallPyInstaller -GptRoot $GptRoot -SkipTests:$SkipTests
$taskRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Copy-Item -LiteralPath (Join-Path $taskRoot 'README.md') -Destination (Join-Path $taskRoot 'dist\README.md') -Force
# Both static ONNX models are permanently hosted in the v1.0 Release and bundled in VoiceExtractor_resources.zip; no re-upload is needed for later releases.
foreach ($taskRole in @('char', 'va')) {
    $legacyModel = Join-Path $taskRoot "dist\anime_speaker_${taskRole}_ecapa.onnx"
    if (Test-Path -LiteralPath $legacyModel -PathType Leaf) {
        Remove-Item -LiteralPath $legacyModel -Force
    }
}
$legacySums = Join-Path $taskRoot 'dist\SHA256SUMS.txt'
if (Test-Path -LiteralPath $legacySums) {
    Remove-Item -LiteralPath $legacySums -Force
}
Write-Host 'Release v1.3.10-bugfixed-2 artifacts are ready in dist.'
