param(
    [switch]$SkipTests,
    [string]$Tag,
    [switch]$AllowEntryChange,
    [switch]$AllowSameBuild,
    [switch]$AllowSameTag,
    [string]$GptRoot
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$parentDir = Split-Path -Path $root -Parent
$grandParentDir = if ($parentDir) { Split-Path -Path $parentDir -Parent } else { $null }
$runtime = $null
$sourceArgs = @()
if (-not $GptRoot) {
    foreach ($folder in @($parentDir, $grandParentDir, $root)) {
        if (-not $folder) { continue }
        $candidate = Join-Path $folder 'resource\python\python.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $runtime = $candidate
            break
        }
    }
}
if (-not $runtime) {
    if (-not $GptRoot) {
        $GptRoot = if ($env:VOICE_EXTRACT_GPT_ROOT) { $env:VOICE_EXTRACT_GPT_ROOT } else { Join-Path $parentDir 'GPT-SoVITS' }
    }
    $GptRoot = (Resolve-Path -LiteralPath $GptRoot).Path
    $runtime = Join-Path $GptRoot 'runtime\python.exe'
    if (-not (Test-Path -LiteralPath $runtime -PathType Leaf)) {
        throw "GPT-SoVITS runtime was not found: $runtime"
    }
    $sourceArgs = @('--gpt-root', $GptRoot)
}

$manifestArgs = @('--code-hotfix') + $sourceArgs
if ($Tag) { $manifestArgs += @('--tag', $Tag) }
if ($AllowEntryChange) { $manifestArgs += '--allow-entry-change' }
if ($AllowSameBuild) { $manifestArgs += '--allow-same-build' }
if ($AllowSameTag) { $manifestArgs += '--allow-same-tag' }

Push-Location -LiteralPath $root
try {
    if (-not $SkipTests) {
        & $runtime -B (Join-Path $root 'tests\run_all.py')
        if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed. Hotfix stopped.' }
    }
    & $runtime -B (Join-Path $root 'scripts\package_resources.py') --patch-only @sourceArgs
    if ($LASTEXITCODE -ne 0) { throw 'Hotfix patch build failed.' }
    & $runtime -B (Join-Path $root 'scripts\generate_update_manifest.py') @manifestArgs
    if ($LASTEXITCODE -ne 0) { throw 'Hotfix manifest generation failed.' }

    $manifestPath = Join-Path $root 'dist\update_manifest.json'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $packs = if ($manifest.packs) { $manifest.packs.PSObject.Properties.Name -join ', ' } else { 'none (full patch)' }
    Write-Host ('Cold packs: {0}' -f $packs)
    Write-Host ('Upload only these two files to release {0}:' -f $manifest.release_tag) -ForegroundColor Green
    foreach ($path in @((Join-Path $root 'dist\VoiceExtractor_patch.zip'), $manifestPath)) {
        $file = Get-Item -LiteralPath $path
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        Write-Host ('{0}  {1} bytes  SHA256 {2}' -f $file.FullName, $file.Length, $hash)
    }
    Write-Host ('First commit the source changes and launcher/update_manifest.json, then push that commit and tag {0}.' -f $manifest.release_tag)
    Write-Host 'Upload VoiceExtractor_patch.zip next and update_manifest.json LAST.'
} finally {
    Pop-Location
}
