$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$evaluationDirectory = Join-Path $projectDirectory 'outputs/reranker/rankaware'
$python = Join-Path $projectDirectory '.venv/Scripts/python.exe'
$trainer = Join-Path $PSScriptRoot 'train_rankaware.py'
$env:HF_HOME = Join-Path $projectDirectory 'cache/hf'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:SPLIT_TRAINING_CUDA_CACHE_LIMIT_GIB = '7'

function Invoke-RankAwarePython {
    param([string[]]$PythonArgs)
    & $python -B -u @PythonArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE for $($PythonArgs -join ' ')"
    }
}

Push-Location -LiteralPath $projectDirectory
try {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'STEP1_PAIRS.md'))) {
        throw 'Complete Step 1 before training.'
    }
    foreach ($fold in @('fold_1', 'fold_2')) {
        foreach ($prompt in @('zero', 'few')) {
            foreach ($rate in @('5e-6', '2e-5')) {
                Invoke-RankAwarePython @($trainer, 'train', '--fold', $fold, '--prompt', $prompt, '--lr', $rate)
            }
            foreach ($rate in @('5e-6', '2e-5')) {
                foreach ($epoch in @('1', '2', '3')) {
                    Invoke-RankAwarePython @($trainer, 'validate-checkpoint', '--fold', $fold, '--prompt', $prompt,
                        '--lr', $rate, '--epoch', $epoch)
                }
            }
            Invoke-RankAwarePython @($trainer, 'select', '--fold', $fold, '--prompt', $prompt)
        }
    }
    foreach ($fold in @('fold_1', 'fold_2')) {
        foreach ($prompt in @('zero', 'few')) {
            if ($prompt -eq 'few') {
                $env:SPLIT_TRAINING_MAX_BATCH = '8'
                $env:SPLIT_TRAINING_CUDA_CACHE_LIMIT_GIB = '6'
            } else {
                $env:SPLIT_TRAINING_MAX_BATCH = '40'
                $env:SPLIT_TRAINING_CUDA_CACHE_LIMIT_GIB = '7'
            }
            Invoke-RankAwarePython @($trainer, 'generate', '--fold', $fold, '--prompt', $prompt)
            Invoke-RankAwarePython @($trainer, 'audit', '--fold', $fold, '--prompt', $prompt)
        }
    }
    Invoke-RankAwarePython @((Join-Path $PSScriptRoot 'report_training.py'))
    Invoke-RankAwarePython @((Join-Path $evaluationDirectory 'evaluate_rankaware.py'))
    Invoke-RankAwarePython @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests',
        (Join-Path $PSScriptRoot 'test_rankaware_pairs.py'))
    Write-Output 'All rank-aware steps and tests completed successfully'
} finally {
    Pop-Location
}
