[CmdletBinding()]
param(
    [ValidateSet("status", "start", "stop", "resume", "view")]
    [string] $Action = "status",
    [ValidateRange(1, 10000000)] [int] $Iterations = 100000,
    [ValidateRange(1, 2048)] [int] $Envs = 1096,
    [switch] $Gui,
    [switch] $Recovery,
    [switch] $Flips,
    [ValidateScript({ $_ -gt 0 -and ![double]::IsInfinity($_) })]
    [double] $Hours
)
$ErrorActionPreference = 'Stop'
$pointer = Join-Path $PSScriptRoot 'logs/B93-current.txt'
function Get-XuanDunRun {
    if (Test-Path -LiteralPath $pointer) {
        $name = (Get-Content -LiteralPath $pointer -Raw).Trim()
        if ($name -notmatch '^b93-[0-9-]+$') { throw 'Invalid run directory name.' }
        return Join-Path $PSScriptRoot "logs/$name"
    }
}
function Open-XuanDunPreview([string] $RunPath) {
    if (!$RunPath) { throw 'No B93 training run.' }
    $pidFile = Join-Path $RunPath 'preview.pid'
    if (Test-Path -LiteralPath $pidFile) {
        $running = Get-Process -Id ([int](Get-Content -LiteralPath $pidFile -Raw)) -ErrorAction SilentlyContinue
        if ($running -and $running.ProcessName -eq 'pythonw') {
            Write-Output "Live viewer is open ($($running.Id))."
            return
        }
    }
    $viewer = $env:B93_PLAY_PYTHON
    if (!$viewer) {
        $viewer = @(
            (Join-Path $PSScriptRoot '.venv-play/Scripts/pythonw.exe'),
            (Join-Path $env:USERPROFILE '.conda/envs/env_isaaclab/pythonw.exe')
        ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    }
    if (!$viewer) { $viewer = (Get-Command pythonw.exe -ErrorAction Stop).Source }
    $preview = Start-Process -FilePath $viewer -WorkingDirectory $PSScriptRoot -WindowStyle Normal -ArgumentList @(
        '-u','scripts/b93_live.py',('"'+$RunPath+'"')
    ) -RedirectStandardOutput "$RunPath/preview.log" -RedirectStandardError "$RunPath/preview-errors.log" -PassThru
    $preview.Id | Set-Content -LiteralPath $pidFile
    Write-Output "Live viewer $($preview.Id)"
}
$dir = Get-XuanDunRun
if ($Action -eq 'view') {
    if (!$dir -or !(Test-Path -LiteralPath "$dir/config.json") -or !(Get-Content -LiteralPath "$dir/config.json" -Raw -Encoding UTF8 | ConvertFrom-Json).gui) {
        throw 'Training with -Gui is required.'
    }
    Open-XuanDunPreview $dir
    return
}
if ($Action -in @('start', 'resume')) {
    $arguments = @('-d', 'Ubuntu', '--', 'bash', 'scripts/b93.sh', $Action, '--iterations', $Iterations, '--envs', $Envs)
    if ($Gui) { $arguments += '--gui' }
    if ($Recovery) { $arguments += '--recovery' }
    if ($Flips) { $arguments += '--flips' }
    if ($PSBoundParameters.ContainsKey('Hours')) {
        $arguments += @('--hours', $Hours.ToString([Globalization.CultureInfo]::InvariantCulture))
    }
    $proc = Start-Process -FilePath 'wsl.exe' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -ArgumentList $arguments -PassThru
    for ($i=0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 250
        $newDir = Get-XuanDunRun
        if ($newDir -and $newDir -ne $dir) {
            Write-Output "B93 session $($proc.Id) -> $newDir"
            if ($Gui) { Open-XuanDunPreview $newDir }
            return
        }
        if ($proc.HasExited) { throw "Launch failed ($($proc.ExitCode)). 3 = already running, 4 = missing checkpoint." }
    }
    throw 'No run directory yet. Check Ubuntu and B93.ps1 status.'
}
if (!$dir) {
    if ($Action -eq 'stop') { Write-Output 'No session running.'; return }
    $bundle = Join-Path $PSScriptRoot 'checkpoints/latest'
    $metadata = Get-Content -LiteralPath "$bundle/config.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Output "Bundled checkpoint: $bundle/latest.pt"
    Write-Output "Step $($metadata.step), $($metadata.updates) updates, $($metadata.clips.Count) motions"
    return
}
Write-Output $dir
$exitFile = Join-Path $dir 'exit-code.txt'
if ($Action -eq 'stop') {
    if (Test-Path -LiteralPath $exitFile) { Write-Output 'Already exited.'; return }
    [IO.File]::WriteAllText((Join-Path $dir 'STOP'), 'stop')
    Write-Output 'Stop requested. Wait for exit before resuming.'
    return
}
$status = Join-Path $dir 'status.json'
if (Test-Path -LiteralPath $status) {
    $snapshot = Get-Content -LiteralPath $status -Raw -Encoding UTF8 | ConvertFrom-Json
    $snapshot | Format-List state,step,target,updates,samples_this_run,elapsed_s,peak_gpu_mib
    if ($snapshot.duration_s) {
        $snapshot | Format-List duration_s,remaining_s,end_reason
    }
    Write-Output "Motions: $($snapshot.per_clip.PSObject.Properties.Name.Count)"
    Write-Output "Last update: $((Get-Item -LiteralPath $status).LastWriteTime)"
}
$ckpt = Join-Path $dir 'latest.pt'
if (Test-Path -LiteralPath $ckpt) { Write-Output "Checkpoint: $ckpt ($((Get-Item -LiteralPath $ckpt).LastWriteTime))" }
if (Test-Path -LiteralPath $exitFile) { Write-Output "Exited with code $((Get-Content -LiteralPath $exitFile -Raw).Trim())" }
$log = Join-Path $dir 'train.log'
if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 10 -Encoding UTF8 }
