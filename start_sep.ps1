# Job queue: state-merging penalty (is state separation the direct cause?). ASCII only. Re-running skips finished jobs and resumes the rest from last.pt.
param(
  [Parameter(Mandatory=$true)][string]$Python,
  [Parameter(Mandatory=$true)][string]$Cifar,
  [Parameter(Mandatory=$true)][string]$Fashion,
  [Parameter(Mandatory=$true)][string]$Root,
  [int]$Slots = 1, [int]$SmokeTasks = 0, [string]$Only = ''
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Root | Out-Null
(Get-Process -Id $PID).ProcessorAffinity = 0xFFFF
$env:PYTHONUNBUFFERED = '1'
$S = '--seeds 42 43 44 45 46'
$jobs = @(
  @('sep_main',     2000, "--group uni --lr 0.001 --kinds sep_1,sep_0.1,spec_2,spec_2+sep_1,spec_1.5+sep_1,clip_1.1+merge_1 $S"),
  @('sep_depth60',  1000, "--group uni --lr 0.001 --depth 60 --kinds sep_1 $S"),
  @('sep_resetopt', 1000, "--group uni --lr 0.001 --reset-opt --kinds sep_1 $S"),
  @('sep_fashion',  1500, "--dataset fashion --group uni --lr 0.001 --kinds sep_1 $S")
)
if ($Only) { $jobs = @($jobs | Where-Object { $Only.Split(',') -contains $_[0] }) }
$run = @()
foreach ($j in $jobs) {
  $out = "$Root\$($j[0])"; $log = "$out.log"
  if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'RUN_DONE' -Quiet)) { "SKIP $($j[0])"; continue }
  while (@($run | Where-Object { -not $_.HasExited }).Count -ge $Slots) { Start-Sleep 3 }
  $n = $j[1]; if ($SmokeTasks) { $n = $SmokeTasks }
  $data = $Cifar; if ($j[2] -match 'dataset fashion') { $data = $Fashion }
  $c = "/c `"`"$Python`" `"$PSScriptRoot\run_cifar.py`" $($j[2]) --tasks $n --data `"$data`" --out `"$out`" >> `"$log`" 2>&1`""
  $p = Start-Process cmd -ArgumentList $c -PassThru -WindowStyle Hidden
  "START $($j[0]) pid $($p.Id) $(Get-Date -Format 'dd/MM HH:mm:ss')"
  $run += $p
  Start-Sleep 2
}
if ($run) { $run | Wait-Process }
foreach ($j in $jobs) { $log = "$Root\$($j[0]).log"; if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'RUN_DONE' -Quiet)) { "OK $($j[0])" } else { "FAIL $($j[0])" } }
"QUEUE_DONE $(Get-Date -Format 'dd/MM HH:mm:ss')"
