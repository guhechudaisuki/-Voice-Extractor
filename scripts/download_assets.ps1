param(
    [string]$WorkspaceRoot = $env:VOICE_EXTRACT_INSTALL_ROOT,
    [ValidateSet('whisper_turbo','whisper_large_v3','whisper_small','anime_whisper','kotoba_whisper_v2','sensevoice_small','funasr_paraformer','all','none')]
    [string]$AsrModel = 'whisper_turbo',
    [switch]$WhatIf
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

function Fetch-File {
    param(
        [string]$Url,
        [string]$Destination,
        [string]$ExpectedSha256 = '',
        [string[]]$FallbackUrls = @(),
        [switch]$PreserveExisting
    )

    $usable = Test-Path -LiteralPath $Destination -PathType Leaf
    if ($usable) {
        $usable = (Get-Item -LiteralPath $Destination).Length -gt 0
    }
    if ($usable -and $ExpectedSha256) {
        $usable = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $ExpectedSha256
        if (-not $usable -and $PreserveExisting) {
            throw "Existing trained model has a different checksum; it was preserved: $Destination"
        }
    }
    if ($usable) {
        Write-Host ('[OK] {0}' -f $Destination) -ForegroundColor Green
        return
    }

    $urls = @($Url) + $FallbackUrls
    if ($Url.StartsWith('https://huggingface.co/')) {
        $mirror = $Url.Replace('https://huggingface.co/', 'https://hf-mirror.com/')
        if ($mirror -notin $FallbackUrls) { $urls = @($mirror) + $urls }
    }
    Write-Host ('DOWNLOAD {0} -> {1}' -f $urls[0], $Destination)
    if ($WhatIf) { return }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    $partial = $Destination + '.part'
    Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
    try {
        for ($i = 0; $i -lt $urls.Count; $i++) {
            try {
                Invoke-WebRequest -Uri $urls[$i] -OutFile $partial -UseBasicParsing
                if ((Get-Item -LiteralPath $partial).Length -eq 0) {
                    throw "Downloaded an empty file: $($urls[$i])"
                }
                if ($ExpectedSha256 -and (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $ExpectedSha256) {
                    throw "Checksum mismatch: $Destination"
                }
                break
            } catch {
                if ($i + 1 -eq $urls.Count) { throw }
                Write-Warning ("Download failed. Retrying {0}" -f $urls[$i + 1])
            }
        }
        Move-Item -LiteralPath $partial -Destination $Destination -Force
    } finally {
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
    }
}

Write-Host 'This script does not install CUDA or PyTorch.' -ForegroundColor Cyan
Fetch-File 'https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/uvr5_weights/HP2_all_vocals.pth?download=true' $uvrModel
Fetch-File 'https://huggingface.co/lj1995/GPT-SoVITS/resolve/main/sv/pretrained_eres2netv2w24s4ep4.ckpt?download=true' (Join-Path $modelRoot 'speaker\eres2net\pretrained_eres2netv2w24s4ep4.ckpt')
Fetch-File 'https://modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k/resolve/master/campplus_voxceleb.bin' (Join-Path $modelRoot 'speaker\campplus_voxceleb\campplus_voxceleb.bin') '5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de'
Fetch-File 'https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/config.json?download=true' (Join-Path $modelRoot 'speaker\wavlm-base-plus-sv\config.json')
Fetch-File 'https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/preprocessor_config.json?download=true' (Join-Path $modelRoot 'speaker\wavlm-base-plus-sv\preprocessor_config.json')
Fetch-File 'https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/pytorch_model.bin?download=true' (Join-Path $modelRoot 'speaker\wavlm-base-plus-sv\pytorch_model.bin') 'e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad'
Fetch-File 'https://github.com/guhechudaisuki/-Voice-Extractor/raw/main/models/anime_t3/classifier_v2.pt' (Join-Path $assetRoot 'models\anime_t3\classifier_v2.pt') 'a43ed3b3d0285d61b72d52b102ab5b0aae388e5e3e2dc88a26c0f56a108747a4' -PreserveExisting
Fetch-File 'https://github.com/guhechudaisuki/-Voice-Extractor/releases/download/v1.0/anime_speaker_char_ecapa.onnx' (Join-Path $assetRoot 'models\anime-speaker-char\anime_speaker_char_ecapa.onnx') 'd4e0ce7d55501fbb1a71d18ae7d3146d6fbd2d5aee8369d3171a82418f44d3a8'
Fetch-File 'https://github.com/guhechudaisuki/-Voice-Extractor/releases/download/v1.0/anime_speaker_va_ecapa.onnx' (Join-Path $assetRoot 'models\anime-speaker-va\anime_speaker_va_ecapa.onnx') '9d2d285e55cb5eb4ba09fe703119cfec4ae715ba3ba4df89a97cfec606e3d986'

Fetch-File 'https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM/resolve/6a61a1833ff2583aabeba044f5c8221f00b67ceb/onnx/model.onnx?download=true' (Join-Path $modelRoot 'speaker\wespeaker-resnet34-lm\onnx\model.onnx') '3955447B0499DC9E0A4541A895DF08B03C69098EBA4E56C02B5603E9F7F4FCBB'
Fetch-File 'https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx?download=true' (Join-Path $assetRoot 'models\overlap\model.onnx') '220AD67CA923BEF2FA91F2390C786097BF305BCEB5E261D4AF67B38E938E1079'
Fetch-File 'https://huggingface.co/mispeech/ced-mini/resolve/main/model.safetensors?download=true' (Join-Path $assetRoot 'models\panns\ced_mini.safetensors') 'e4070d02ca53ec7a1df83bbf779a0e70bc2bbc0a9bacde6330e1dc37c990b215' -FallbackUrls @('https://hf-mirror.com/mispeech/ced-mini/resolve/main/model.safetensors?download=true')
Fetch-File 'https://github.com/guhechudaisuki/-Voice-Extractor/raw/main/models/panns/class_labels_indices.csv' (Join-Path $assetRoot 'models\panns\class_labels_indices.csv') -FallbackUrls @('https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv')

if ($AsrModel -in 'sensevoice_small','all') {
    $senseVoice = 'https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main'
    foreach ($name in 'model.int8.onnx','tokens.txt') {
        Fetch-File ("{0}/{1}?download=true" -f $senseVoice, $name) (Join-Path $senseVoiceRoot $name)
    }
}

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
    if ($whisperReady) {
        Write-Host ("[OK] $version`: {0}" -f $whisperSnapshots) -ForegroundColor Green
    } else {
        $hf = Get-Command hf -ErrorAction SilentlyContinue
        if (-not $hf) { $hf = Get-Command huggingface-cli -ErrorAction SilentlyContinue }
        if ($hf -or $WhatIf) {
            if ($WhatIf) {
                Write-Host ("DOWNLOAD $version -> {0}" -f $whisperCache)
            } else {
                $whisperArgs = @('download', $version, '--cache-dir', $whisperCache,
                    '--include', 'config.json', 'generation_config.json', 'preprocessor_config.json', 'model.safetensors',
                    'model.bin', 'vocabulary.json', 'vocabulary.txt',
                    'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'normalizer.json',
                    'special_tokens_map.json', 'added_tokens.json')
                if (-not $env:HF_ENDPOINT) {
                    try {
                        $env:HF_ENDPOINT = 'https://hf-mirror.com'
                        & $hf.Source @whisperArgs
                        if ($LASTEXITCODE -ne 0) { throw 'Whisper mirror failed.' }
                    } catch {
                        Write-Warning 'Whisper mirror failed. Retrying Hugging Face.'
                        Remove-Item -LiteralPath Env:HF_ENDPOINT -ErrorAction SilentlyContinue
                        & $hf.Source @whisperArgs
                        if ($LASTEXITCODE -ne 0) { throw 'Whisper download failed.' }
                    } finally {
                        Remove-Item -LiteralPath Env:HF_ENDPOINT -ErrorAction SilentlyContinue
                    }
                } else {
                    & $hf.Source @whisperArgs
                    if ($LASTEXITCODE -ne 0) { throw 'Whisper download failed.' }
                }
            }
        } else {
            Write-Warning 'hf/huggingface-cli not found; download Whisper manually.'
        }
    }
}

$funAsr = @(
    @('iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch', 'speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch'),
    @('iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', 'speech_fsmn_vad_zh-cn-16k-common-pytorch'),
    @('iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', 'punc_ct-transformer_zh-cn-common-vocab272727-pytorch')
)
$missingFunAsr = @()
foreach ($item in $funAsr) {
    if ($item[1] -notlike 'speech_fsmn_vad_*' -and $AsrModel -notin 'funasr_paraformer','all') { continue }
    $destination = Join-Path $asrRoot $item[1]
    $modelFile = Join-Path $destination 'model.pt'
    if ((Test-Path -LiteralPath $modelFile -PathType Leaf) -and (Get-Item -LiteralPath $modelFile).Length -gt 0) {
        Write-Host ('[OK] FunASR: {0}' -f $destination) -ForegroundColor Green
    } else {
        $missingFunAsr += ,$item
    }
}

if ($missingFunAsr.Count -gt 0) {
    $modelscope = Get-Command modelscope -ErrorAction SilentlyContinue
    foreach ($item in $missingFunAsr) {
        $destination = Join-Path $asrRoot $item[1]
        if ($WhatIf) {
            Write-Host ('DOWNLOAD {0} -> {1}' -f $item[0], $destination)
        } elseif ($modelscope) {
            New-Item -ItemType Directory -Force -Path $destination | Out-Null
            & $modelscope.Source download --model $item[0] --local_dir $destination
            if ($LASTEXITCODE -ne 0) { throw "ModelScope download failed: $($item[0])" }
        } else {
            Write-Warning ('modelscope CLI not found; cannot download {0}.' -f $item[0])
        }
    }
}

if ($WhatIf) {
    Write-Host 'WhatIf complete. No files were downloaded.'
} else {
    & (Join-Path $PSScriptRoot 'check_assets.ps1') -WorkspaceRoot $WorkspaceRoot -AsrModel $AsrModel
}
