param([switch]$SkipGenerate)

$ErrorActionPreference = 'Stop'
$stageDirectory = $PSScriptRoot
$projectDirectory = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $stageDirectory))
$python = Join-Path $projectDirectory '.venv\Scripts\python.exe'
$env:HF_HOME = Join-Path $projectDirectory 'cache\hf'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:SPLIT_TRAINING_CUDA_CACHE_LIMIT_GIB = '7'

function Invoke-StagedPython {
    param([string[]]$CommandArgs)
    & $python -B -u @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python failed with code $LASTEXITCODE for $($CommandArgs -join ' ')"
    }
}

Push-Location -LiteralPath $projectDirectory
try {
    if (-not (Test-Path -LiteralPath (Join-Path $stageDirectory 'STAGE0_REPORT.md'))) {
        throw 'The completed Stage 0 report is required.'
    }
    if (-not $SkipGenerate) {
        Invoke-StagedPython @((Join-Path $stageDirectory 'stage1_generate.py'))
    }
    foreach ($fold in @('fold_1', 'fold_2')) {
        Invoke-StagedPython @((Join-Path $stageDirectory 'stage1_groups.py'), '--fold', $fold)
    }
    foreach ($fold in @('fold_1', 'fold_2')) {
        foreach ($variant in @('dpo_01','dpo_10','bt')) {
            Invoke-StagedPython @((Join-Path $stageDirectory 'stage1_train.py'), '--fold', $fold, '--variant', $variant)
        }
        Invoke-StagedPython @((Join-Path $stageDirectory 'stage1_select.py'), '--fold', $fold)
    }
    Invoke-StagedPython @((Join-Path $stageDirectory 'stage1_select.py'), '--report-only')
} finally {
    Pop-Location
}
