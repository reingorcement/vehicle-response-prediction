param(
    [string]$RunName,
    [string]$CarSimDatabase,
    [int]$Episodes = 1000,
    [int]$MaxSteps = 1500,
    [string]$Device = 'cuda:0',
    [ValidateRange(0.001,81)][double]$SteeringLimitDeg = 81,
    [string]$CondaEnvironment = 'vehicle-response-rl',
    [string]$ResumeCheckpoint,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$trainingScript = Join-Path $PSScriptRoot 'train_joint.py'
Get-Command conda -ErrorAction Stop | Out-Null
if ($CheckOnly) {
    & conda run --no-capture-output --name $CondaEnvironment python $trainingScript --check --device $Device
    exit $LASTEXITCODE
}
if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw 'Provide a new RunName using letters, digits, underscores or hyphens.' }
if (-not $CarSimDatabase) { throw 'Legacy circle controller: provide -CarSimDatabase. For stability control use run_stability.ps1.' }
$runDirectory = Join-Path $projectRoot ('runs\' + $RunName)
$extraArguments = @()
if ($SteeringLimitDeg -gt 0) { $extraArguments = @('--steering-limit-deg', $SteeringLimitDeg) }
if ($ResumeCheckpoint) {
    $resolvedCheckpoint = (Resolve-Path -LiteralPath $ResumeCheckpoint -ErrorAction Stop).Path
    $extraArguments += @('--resume', $resolvedCheckpoint)
}
& conda run --no-capture-output --name $CondaEnvironment python $trainingScript `
    --carsim-db $CarSimDatabase `
    --run-dir $runDirectory --episodes $Episodes --max-steps $MaxSteps `
    --device $Device --predictor-device cpu --save-every 1 @extraArguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& conda run --no-capture-output --name $CondaEnvironment python (Join-Path $PSScriptRoot 'summarize_collected_data.py') `
    (Join-Path $runDirectory 'episodes') --output (Join-Path $runDirectory 'collected_data_summary.json')
exit $LASTEXITCODE
