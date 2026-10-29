param(
    [ValidateSet('check','baseline','train','evaluate')][string]$Mode = 'check',
    [string]$Config,
    [string]$RunName,
    [string]$Checkpoint,
    [int]$Episodes = 0,
    [int]$MaxSteps = 0,
    [string]$Device,
    [string]$CondaEnvironment = 'vehicle-response-rl'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Config) { $Config = Join-Path $projectRoot 'configs\stability_server.yaml' }
$Config = (Resolve-Path -LiteralPath $Config).Path
Get-Command conda -ErrorAction Stop | Out-Null
$arguments = @('--config', $Config, '--mode', $Mode)
if ($Mode -ne 'check') {
    if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw 'Provide a new RunName using letters, digits, underscores or hyphens.' }
    $arguments += @('--run-dir', (Join-Path $projectRoot ('runs\' + $RunName)))
}
if ($Checkpoint) { $arguments += @('--checkpoint', (Resolve-Path -LiteralPath $Checkpoint).Path) }
if ($Episodes -lt 0 -or $MaxSteps -lt 0) { throw 'Episodes and MaxSteps cannot be negative.' }
if ($Episodes -gt 0) { $arguments += @('--episodes', $Episodes) }
if ($MaxSteps -gt 0) { $arguments += @('--max-steps', $MaxSteps) }
if ($Device) { $arguments += @('--device', $Device) }
$entrypoint = if ($Mode -in @('baseline', 'evaluate')) { 'evaluate_stability.py' } else { 'train_stability.py' }
& conda run --no-capture-output --name $CondaEnvironment python -X utf8 (Join-Path $PSScriptRoot $entrypoint) @arguments
exit $LASTEXITCODE
