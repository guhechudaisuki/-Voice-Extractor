param(
    [switch]$InstallPyInstaller,
    [string]$GptRoot,
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$parentDir = Split-Path $root -Parent
$grandParentDir = if ($parentDir) { Split-Path $parentDir -Parent } else { $null }
$candidateRes = @(
    (Join-Path $parentDir 'resource')
)
if ($grandParentDir) {
    $candidateRes += (Join-Path $grandParentDir 'resource')
}
$candidateRes += (Join-Path $root 'resource')
$localRes = $candidateRes | Where-Object { Test-Path (Join-Path $_ 'python\python.exe') } | Select-Object -First 1
if (-not $localRes) {
    $localRes = Join-Path $root 'resource'
}
if ((Test-Path (Join-Path $localRes 'python\python.exe')) -and -not $GptRoot) {
    $runtime = (Resolve-Path (Join-Path $localRes 'python\python.exe')).Path
    $pkgArgs = @()
} else {
    $defaultGptRoot = if ($env:VOICE_EXTRACT_GPT_ROOT) { $env:VOICE_EXTRACT_GPT_ROOT } else { Join-Path $root '..\GPT-SoVITS' }
    if (-not $GptRoot) { $GptRoot = $defaultGptRoot }
    $GptRoot = (Resolve-Path -LiteralPath $GptRoot).Path
    $runtime = Join-Path $GptRoot 'runtime\python.exe'
    if (-not (Test-Path $runtime)) { throw "GPT-SoVITS runtime was not found: $runtime" }
    $required = @(
        (Join-Path $GptRoot 'tools\uvr5'),
        (Join-Path $GptRoot 'GPT_SoVITS\eres2net'),
        (Join-Path $GptRoot 'runtime\ffmpeg.exe'),
        (Join-Path $GptRoot 'runtime\ffprobe.exe')
    )
    foreach ($path in $required) {
        if (-not (Test-Path $path)) { throw "Desktop build dependency was not found: $path" }
    }
    $pkgArgs = @('--gpt-root', $GptRoot)
}
if ($InstallPyInstaller) {
    & $runtime -m pip install pyinstaller
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller installation failed' }
}
& $runtime -m pip show pyinstaller *> $null
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller is not installed. Run .\scripts\build_launcher.ps1 -InstallPyInstaller' }
Push-Location $root
try {
    if (-not $SkipTests) {
        & $runtime -B (Join-Path $root 'tests\run_all.py')
        if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed. Build stopped.' }
    }
    & $runtime -B (Join-Path $root 'scripts\package_resources.py') @pkgArgs
    if ($LASTEXITCODE -ne 0) { throw 'Resource package build failed' }
    & $runtime -m PyInstaller --noconfirm --clean (Join-Path $root 'VoiceExtractor.spec')
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed' }
    & $runtime -B (Join-Path $root 'scripts\generate_update_manifest.py') --tag v1.3.10-bugfixed-2
    if ($LASTEXITCODE -ne 0) { throw 'Update manifest generation failed' }
} finally {
    Pop-Location
}
Write-Host ("Built {0}" -f (Join-Path $root 'dist\VoiceExtractor.exe')) -ForegroundColor Green
