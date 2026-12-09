param([switch]$InstallPyInstaller, [string]$GptRoot)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'build_launcher.ps1') -InstallPyInstaller:$InstallPyInstaller -GptRoot $GptRoot
$taskRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Copy-Item -LiteralPath (Join-Path $taskRoot 'README.md') -Destination (Join-Path $taskRoot 'dist\README.md') -Force
$taskFiles = @('VoiceExtractor.exe', 'VoiceExtractor_patch.zip', 'VoiceExtractor_resources.zip', 'update_manifest.json')
foreach ($taskRole in @('char', 'va')) {
    $taskModelName = "anime_speaker_${taskRole}_ecapa.onnx"
    Copy-Item -LiteralPath (Join-Path $taskRoot "models\anime-speaker-$taskRole\$taskModelName") -Destination (Join-Path $taskRoot "dist\$taskModelName") -Force
    $taskFiles += $taskModelName
}
$taskHashes = foreach ($taskFile in $taskFiles) {
    $taskHash = Get-FileHash -LiteralPath (Join-Path $taskRoot "dist\$taskFile") -Algorithm SHA256
    '{0}  {1}' -f $taskHash.Hash.ToLowerInvariant(), $taskFile
}
$taskHashes | Set-Content -LiteralPath (Join-Path $taskRoot 'dist\SHA256SUMS.txt') -Encoding ascii
Write-Host 'Release v1.2.4 artifacts and SHA256SUMS.txt are ready in dist.'
