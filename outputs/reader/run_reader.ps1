param([ValidateSet(4096, 4116)][int]$MaxInputTokens)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
$env:HF_HOME = Join-Path $PSScriptRoot 'hf'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'

function Invoke-ReaderStep {
    param([string[]]$ReaderArgs)
    & $python -B -u @ReaderArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Reader command exited with code $LASTEXITCODE for $($ReaderArgs -join ' ')"
    }
}

Push-Location -LiteralPath $projectRoot
try {
    if (-not ((Test-Path -LiteralPath (Join-Path $PSScriptRoot 'contexts.json')) -and
              (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'sample_ids.json')))) {
        Invoke-ReaderStep @((Join-Path $PSScriptRoot 'reader_contexts.py'))
    }
    $generator = Join-Path $PSScriptRoot 'reader_generate.py'
    & $python -B -u $generator 'smoke'
    $smokeCode = $LASTEXITCODE
    if ($smokeCode -ne 0 -and $smokeCode -ne 3) {
        throw "Smoke execution stopped with code $smokeCode"
    }
    if ($smokeCode -eq 0) {
        $generationArgs = @($generator, 'full')
        if ($PSBoundParameters.ContainsKey('MaxInputTokens')) {
            $generationArgs += @('--max-input-tokens', "$MaxInputTokens")
        }
        Invoke-ReaderStep $generationArgs
        Invoke-ReaderStep @((Join-Path $PSScriptRoot 'reader_report.py'))
    } else {
        Write-Output 'The smoke gate failed. Full generation will not start.'
    }
    Invoke-ReaderStep @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests', $PSScriptRoot,
        'outputs/reranker/staged', 'outputs/split_training/rankaware/test_rankaware_pairs.py')
    if ($smokeCode -eq 3) {
        exit 3
    }
    Write-Output 'Reader experiment and tests completed successfully'
} finally {
    Pop-Location
}
