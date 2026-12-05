$ErrorActionPreference = 'Stop'
$stageDirectory = $PSScriptRoot
$projectDirectory = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $stageDirectory))
$python = Join-Path $projectDirectory '.venv\Scripts\python.exe'
$env:HF_HOME = Join-Path $projectDirectory 'cache\hf'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'

function Invoke-StagedPython {
    param([string[]]$CommandArgs)
    & $python -B -u @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python failed with code $LASTEXITCODE for $($CommandArgs -join ' ')"
    }
}

Push-Location -LiteralPath $projectDirectory
try {
    foreach ($stage in @(2, 3, 4)) {
        $previous = Join-Path $stageDirectory "STAGE$($stage-1)_REPORT.md"
        if (-not (Test-Path -LiteralPath $previous)) {
            throw "The report for stage $($stage-1) is required."
        }
        Write-Output "Starting Stage $stage"
        Invoke-StagedPython @((Join-Path $stageDirectory 'evaluate.py'), '--stage', "$stage")
        Invoke-StagedPython @((Join-Path $stageDirectory 'stage_reports.py'), '--stage', "$stage")
    }
    Invoke-StagedPython @((Join-Path $stageDirectory 'stage_reports.py'), '--stage', '5')
    Invoke-StagedPython @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests', $stageDirectory)
} finally {
    Pop-Location
}
