param(
    [ValidateSet('verify','extract','prepare','download','ingest','pilot','queue','evaluate','dashboard','review','source_catalog','source_budget','pilot_wait','profile','benchmark','dev','report','dev_pilot','dev_train','dev_diagnostics','guitarset','guitarset_prepare','dev_error_examples','dev_lr_trial','research_prepare','dev_regularization_trial','guitarset_evaluate','dev_architecture_pilot','dev_architecture_train','dev_seed_replicates','weekly_real_audio','dev_final_evaluate','guitarset_transfer_complete','guitarset_cv_pilot','guitarset_cv_train')]
    [Parameter(Mandatory=$true)][string]$Task,
    [string]$Chunk,
    [string]$ExperimentId,
    [string]$AttemptId,
    [string]$Config = "$PSScriptRoot\training_config.json",
    [int]$Port = 8765,
    [switch]$Final
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$settings = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
$root = [IO.Path]::GetFullPath($settings.root)
$directory = Join-Path $root ('monitors\' + $Task + '\' + $(if ($Chunk) {$Chunk} else {'all'}))
New-Item -ItemType Directory -Path $directory -Force | Out-Null
if ($Task -in @('weekly_real_audio','dev_final_evaluate','guitarset_transfer_complete','guitarset_cv_pilot','guitarset_cv_train')) {
    if (-not $ExperimentId) {throw 'Weekly tasks require -ExperimentId'}
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot 'weekly_real_audio.py') + '"'), $Task, '--config', ('"' + $Config + '"'), '--experiment-id', $ExperimentId)
} elseif ($Task -in @('dev_architecture_train','dev_seed_replicates')) {
    if (-not $ExperimentId) {throw 'dev_architecture_train requires -ExperimentId'}
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot ($Task + '.py')) + '"'), '--config', ('"' + $Config + '"'), '--experiment-id', $ExperimentId)
} elseif ($Task -eq 'dashboard') {
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot 'dashboard_ui.py') + '"'), '--root', ('"' + (Join-Path $root 'monitors') + '"'), '--port', $Port)
} elseif ($Task -in @('dev','report','guitarset')) {
    $script = if ($Task -eq 'dev') {'dev_workflow.py'} elseif ($Task -eq 'guitarset') {'guitarset_download.py'} else {'research_report.py'}
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot $script) + '"'), '--config', ('"' + $Config + '"'))
} elseif ($Task -eq 'review') {
    if (-not $Chunk) {throw 'review requires -Chunk'}
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot 'review_synthtab.py') + '"'), '--config', ('"' + $Config + '"'), '--chunk', $Chunk)
} elseif ($Task -in @('source_catalog','source_budget')) {
    if (-not $Chunk) {throw 'source_catalog requires -Chunk'}
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot 'inspect_source.py') + '"'), '--config', ('"' + $Config + '"'), '--chunk', $Chunk)
    if ($Task -eq 'source_budget') {$arguments += '--verified-budget'}
} elseif ($Task -eq 'pilot_wait') {
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot 'pilot_when_ready.py') + '"'), '--config', ('"' + $Config + '"'))
} else {
    $arguments = @('-u', ('"' + (Join-Path $PSScriptRoot 'experiment_runner.py') + '"'), $Task, '--config', ('"' + $Config + '"'))
    if ($Chunk) {$arguments += @('--chunk', $Chunk)}
    if ($ExperimentId) {$arguments += @('--experiment-id', $ExperimentId)}
    if ($AttemptId) {$arguments += @('--attempt-id', $AttemptId)}
    if ($Final) {$arguments += '--final'}
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $directory "$stamp.launch.stdout.log") -RedirectStandardError (Join-Path $directory "$stamp.launch.stderr.log")
Write-Host "PID $($process.Id); logs: $directory"
if ($Task -eq 'dashboard') {Write-Host "http://127.0.0.1:$Port"}
