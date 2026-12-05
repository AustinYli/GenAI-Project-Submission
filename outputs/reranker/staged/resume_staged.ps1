$ErrorActionPreference = 'Stop'

try {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'STAGE1_REPORT.md'))) {
        Write-Output 'Resuming Stage 1 from saved epochs'
        & (Join-Path $PSScriptRoot 'run_stage1.ps1') -SkipGenerate
    }
    & (Join-Path $PSScriptRoot 'run_after_stage1.ps1')
    Write-Output 'Staged experiment and tests completed successfully'
} catch {
    Write-Error -ErrorRecord $_ -ErrorAction Continue
    exit 1
}
