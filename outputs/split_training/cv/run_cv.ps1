param(
    [switch]$ArticleDisjointOnly,
    [switch]$FewOnly
)

$ErrorActionPreference = 'Stop'
if ($ArticleDisjointOnly -and $FewOnly) {
    throw 'The article-disjoint check uses the zero-shot model.'
}
$cvDirectory = $PSScriptRoot
$projectDirectory = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $cvDirectory))
$python = Join-Path $projectDirectory '.venv\Scripts\python.exe'
$env:HF_HOME = Join-Path $projectDirectory 'cache\hf'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:SPLIT_TRAINING_CUDA_CACHE_LIMIT_GIB = '7'
$env:SPLIT_TRAINING_NF4_FEW_SEQUENCES = '32'

function Invoke-CvModule {
    param([string[]]$CommandArgs)
    & $python -u @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE for $($CommandArgs -join ' ')"
    }
}

Push-Location -LiteralPath $projectDirectory
try {
    if ($ArticleDisjointOnly) {
        Invoke-CvModule @('-m', 'hybrid_claims.split_training_cv_reuse', '--merge-disjoint-samples')
    }
    $foldNames = if ($ArticleDisjointOnly) { @('article_disjoint') } else { @('fold_1', 'fold_2') }
    $prompts = if ($ArticleDisjointOnly) { @('zero') } elseif ($FewOnly) { @('few') } else { @('zero', 'few') }
    $optionalArgs = if ($ArticleDisjointOnly) { @('--include-article-disjoint') } else { @() }
    foreach ($promptForm in $prompts) {
        foreach ($foldName in $foldNames) {
            $foldDirectory = Join-Path $cvDirectory $foldName
            foreach ($phase in @('sample', 'pairs', 'fit', 'generate')) {
                Write-Output "Running $foldName $promptForm $phase"
                $phaseArgs = @('-m', 'hybrid_claims.split_training_cv_fit', $phase,
                               '--fold-dir', $foldDirectory, '--prompt', $promptForm)
                if ($phase -eq 'fit') {
                    foreach ($learningRate in @('5e-06', '2e-05')) {
                        Invoke-CvModule ($phaseArgs + @('--lr', $learningRate))
                    }
                } else {
                    Invoke-CvModule $phaseArgs
                }
            }
        }
    }
    foreach ($backend in @('bge', 'e5')) {
        Invoke-CvModule (@('-m', 'hybrid_claims.split_training_cv_metrics', 'score', $backend) + $optionalArgs)
    }
    Invoke-CvModule @('-m', 'hybrid_claims.split_training_cv_metrics', 'report')
    Invoke-CvModule @('-m', 'pytest', '-q', 'tests')
} finally {
    Pop-Location
}
