param(
    [string]$WorkspaceRoot = $env:VOICE_EXTRACT_INSTALL_ROOT,
    [ValidateSet('whisper_turbo','whisper_large_v3','whisper_small','anime_whisper','kotoba_whisper_v2','sensevoice_small','funasr_paraformer','all','none')]
    [string]$AsrModel = 'whisper_turbo'
)

$ErrorActionPreference = 'Stop'
if (-not $WorkspaceRoot) { $WorkspaceRoot = Split-Path -Parent $PSScriptRoot }
$assetRoot = if ($env:VOICE_EXTRACT_ASSET_ROOT) { $env:VOICE_EXTRACT_ASSET_ROOT }
             elseif ((Split-Path -Leaf $WorkspaceRoot) -eq 'resource') { $WorkspaceRoot }
             else { Join-Path $WorkspaceRoot 'resource' }
$modelRoot = if ($env:VOICE_EXTRACT_MODEL_ROOT) { $env:VOICE_EXTRACT_MODEL_ROOT } else { Join-Path $assetRoot 'model' }
$uvrModel = if ($env:VOICE_EXTRACT_UVR_MODEL) { $env:VOICE_EXTRACT_UVR_MODEL } else { Join-Path $assetRoot 'models\uvr5\HP2_all_vocals.pth' }
$asrRoot = if ($env:VOICE_EXTRACT_ASR_MODELS) { $env:VOICE_EXTRACT_ASR_MODELS } else { Join-Path $modelRoot 'stt' }
$senseVoiceRoot = if ($env:VOICE_EXTRACT_SENSEVOICE_MODEL) { $env:VOICE_EXTRACT_SENSEVOICE_MODEL } else { Join-Path $asrRoot 'sensevoice-small-onnx' }
$whisperCache = if ($env:VOICE_EXTRACT_WHISPER_CACHE) { $env:VOICE_EXTRACT_WHISPER_CACHE } else { Join-Path $modelRoot 'stt\whisper\hf_cache' }
$python = if ($env:VOICE_EXTRACT_PYTHON) { $env:VOICE_EXTRACT_PYTHON } else { Join-Path $assetRoot 'python\python.exe' }
$ffmpeg = if ($env:VOICE_EXTRACT_FFMPEG) { $env:VOICE_EXTRACT_FFMPEG } else { Join-Path $assetRoot 'tools\ffmpeg.exe' }
$ffprobe = if ($env:VOICE_EXTRACT_FFPROBE) { $env:VOICE_EXTRACT_FFPROBE } else { Join-Path $assetRoot 'tools\ffprobe.exe' }

function Test-Asset {
    param([hashtable]$Asset)
    if (-not (Test-Path -LiteralPath $Asset.Path -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Asset.Path).Length -eq 0) { return $false }
    if ($Asset.Hash) {
        return (Get-FileHash -LiteralPath $Asset.Path -Algorithm SHA256).Hash -eq $Asset.Hash
    }
    return $true
}

$checks = @(
    @{ Name='Python runtime'; Path=$python },
    @{ Name='FFmpeg'; Path=$ffmpeg },
    @{ Name='FFprobe'; Path=$ffprobe },
    @{ Name='UVR5 vocals'; Path=$uvrModel },
    @{ Name='ERes2NetV2'; Path=(Join-Path $modelRoot 'speaker\eres2net\pretrained_eres2netv2w24s4ep4.ckpt') },
    @{ Name='FSMN-VAD'; Path=(Join-Path $asrRoot 'speech_fsmn_vad_zh-cn-16k-common-pytorch\model.pt') },
    @{ Name='CAM++'; Path=(Join-Path $modelRoot 'speaker\campplus_voxceleb\campplus_voxceleb.bin'); Hash='5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de' },
    @{ Name='WavLM SV'; Path=(Join-Path $modelRoot 'speaker\wavlm-base-plus-sv\pytorch_model.bin'); Hash='e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad' },
    @{ Name='Identity classifier'; Path=(Join-Path $assetRoot 'models\anime_t3\classifier_v2.pt'); Hash='a43ed3b3d0285d61b72d52b102ab5b0aae388e5e3e2dc88a26c0f56a108747a4' },
    @{ Name='Anime character ONNX'; Path=(Join-Path $assetRoot 'models\anime-speaker-char\anime_speaker_char_ecapa.onnx') },
    @{ Name='Anime voice actor ONNX'; Path=(Join-Path $assetRoot 'models\anime-speaker-va\anime_speaker_va_ecapa.onnx') },
    @{ Name='WavLM config'; Path=(Join-Path $modelRoot 'speaker\wavlm-base-plus-sv\config.json') },
    @{ Name='WavLM preprocessor'; Path=(Join-Path $modelRoot 'speaker\wavlm-base-plus-sv\preprocessor_config.json') },
    @{
        Name='WeSpeaker ONNX'
        Path=(Join-Path $modelRoot 'speaker\wespeaker-resnet34-lm\onnx\model.onnx')
        Hash='3955447B0499DC9E0A4541A895DF08B03C69098EBA4E56C02B5603E9F7F4FCBB'
    },
    @{ Name='Overlap ONNX'; Path=(Join-Path $assetRoot 'models\overlap\model.onnx') },
    @{ Name='CED-Mini'; Path=(Join-Path $assetRoot 'models\panns\ced_mini.safetensors') },
    @{ Name='AudioSet labels'; Path=(Join-Path $assetRoot 'models\panns\class_labels_indices.csv') }
)
if ($AsrModel -in 'sensevoice_small','all') {
    foreach ($name in 'model.int8.onnx','tokens.txt') {
        $checks += @{ Name="SenseVoice $name"; Path=(Join-Path $senseVoiceRoot $name) }
    }
}
if ($AsrModel -in 'funasr_paraformer','all') {
    $checks += @(
        @{ Name='Paraformer'; Path=(Join-Path $asrRoot 'speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch\model.pt') },
        @{ Name='CT-Punc'; Path=(Join-Path $asrRoot 'punc_ct-transformer_zh-cn-common-vocab272727-pytorch\model.pt') }
    )
}
$missing = @($checks | Where-Object { -not (Test-Asset $_) })
foreach ($item in $checks) {
    if (Test-Asset $item) { Write-Host ("[OK]   {0}: {1}" -f $item.Name,$item.Path) -ForegroundColor Green }
    else { Write-Host ("[MISS] {0}: {1}" -f $item.Name,$item.Path) -ForegroundColor Yellow }
}
if ($missing.Count -gt 0) { Write-Error ('Missing {0} asset(s). Run download_assets.ps1 or follow README.' -f $missing.Count) }

$whisperVersions = @()
if ($AsrModel -in 'whisper_turbo','all') { $whisperVersions += 'openai/whisper-large-v3-turbo' }
if ($AsrModel -in 'whisper_large_v3','all') { $whisperVersions += 'openai/whisper-large-v3' }
if ($AsrModel -in 'whisper_small','all') { $whisperVersions += 'openai/whisper-small' }
if ($AsrModel -in 'anime_whisper','all') { $whisperVersions += 'litagin/anime-whisper' }
if ($AsrModel -in 'kotoba_whisper_v2','all') { $whisperVersions += 'kotoba-tech/kotoba-whisper-v2.0-faster' }
foreach ($version in $whisperVersions) {
    $whisperSnapshots = Join-Path $whisperCache ("models--{0}\snapshots" -f $version.Replace('/', '--'))
    $whisperReady = (Test-Path -LiteralPath $whisperSnapshots -PathType Container) -and
        (@(Get-ChildItem -LiteralPath $whisperSnapshots -Directory | Where-Object {
            $ct2 = (Test-Path -LiteralPath (Join-Path $_.FullName 'model.bin') -PathType Leaf) -and
                ((Test-Path -LiteralPath (Join-Path $_.FullName 'vocabulary.json') -PathType Leaf) -or
                 (Test-Path -LiteralPath (Join-Path $_.FullName 'vocabulary.txt') -PathType Leaf))
            $hfSnapshot = (Test-Path -LiteralPath (Join-Path $_.FullName 'config.json') -PathType Leaf) -and
            ((Test-Path -LiteralPath (Join-Path $_.FullName 'tokenizer.json') -PathType Leaf) -or
             (Test-Path -LiteralPath (Join-Path $_.FullName 'vocab.json') -PathType Leaf)) -and
            ((Test-Path -LiteralPath (Join-Path $_.FullName 'model.safetensors') -PathType Leaf) -or
             (Test-Path -LiteralPath (Join-Path $_.FullName 'pytorch_model.bin') -PathType Leaf))
            $ct2 -or $hfSnapshot
        }).Count -gt 0)
    if (-not $whisperReady) { Write-Error ("Missing {0} snapshot: {1}" -f $version, $whisperSnapshots) }
    Write-Host ("[OK]   {0}: {1}" -f $version, $whisperSnapshots) -ForegroundColor Green
}
Write-Host 'Asset check passed.' -ForegroundColor Green
