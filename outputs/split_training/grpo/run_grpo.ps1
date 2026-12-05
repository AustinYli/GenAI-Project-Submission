$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$evaluationDirectory = Join-Path $project 'outputs/reranker/grpo'
$python = Join-Path $project '.venv/Scripts/python.exe'
$train = Join-Path $PSScriptRoot 'grpo_train.py'
$select = Join-Path $PSScriptRoot 'grpo_selection.py'
$evaluate = Join-Path $evaluationDirectory 'grpo_evaluate.py'
$env:HF_HOME = Join-Path $project 'cache/hf'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:SPLIT_TRAINING_CUDA_CACHE_LIMIT_GIB = '6'

function Invoke-GrpoPython {
    param([string[]]$Arguments)
    & $python -B -u @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "GRPO Python exited with code $LASTEXITCODE for $($Arguments -join ' ')"
    }
}

Push-Location -LiteralPath $project
try {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'reward_equivalence.json'))) {
        Invoke-GrpoPython @((Join-Path $PSScriptRoot 'grpo_reward.py'), '--verify-archive')
    }
    foreach ($check in @('prefix', 'gradient')) {
        if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot "${check}_equivalence.json"))) {
            Invoke-GrpoPython @((Join-Path $PSScriptRoot 'grpo_equivalence.py'), $check)
        }
    }
    Invoke-GrpoPython @($evaluate, '--assert-baselines')
    $pilotPath = Join-Path $PSScriptRoot 'pilot.json'
    if (-not (Test-Path -LiteralPath $pilotPath)) {
        Invoke-GrpoPython @($train, 'pilot')
    }
    Invoke-GrpoPython @($evaluate, '--report-pilot')
    $pilot = Get-Content -LiteralPath $pilotPath -Raw | ConvertFrom-Json
    if ($pilot.passed -eq $true) {
        foreach ($fold in @('fold_1', 'fold_2')) {
            foreach ($rate in @('5e-6', '2e-5')) {
                Invoke-GrpoPython @($train, 'train', '--fold', $fold, '--lr', $rate)
                foreach ($epoch in @('1', '2')) {
                    Invoke-GrpoPython @($select, 'score', '--fold', $fold, '--lr', $rate, '--epoch', $epoch)
                }
            }
            Invoke-GrpoPython @($select, 'select', '--fold', $fold)
        }
        foreach ($fold in @('fold_1', 'fold_2')) {
            Invoke-GrpoPython @($select, 'generate', '--fold', $fold)
        }
        Invoke-GrpoPython @($evaluate)
    } else {
        Write-Output 'Stopped at the predeclared pilot gate'
    }
    Invoke-GrpoPython @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests', 'outputs/reader',
        'outputs/reranker/staged', 'outputs/split_training/rankaware/test_rankaware_pairs.py',
        $PSScriptRoot, $evaluationDirectory)
    Write-Output 'Authorized GRPO stages and tests completed'
} finally {
    Pop-Location
}
