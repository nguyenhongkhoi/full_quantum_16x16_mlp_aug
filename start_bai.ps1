# Job queue for the paper runs. ASCII only. Re-running skips finished jobs and resumes the rest from last.pt.
param(
  [Parameter(Mandatory=$true)][string]$Python,
  [Parameter(Mandatory=$true)][string]$Cifar,
  [Parameter(Mandatory=$true)][string]$Fashion,
  [Parameter(Mandatory=$true)][string]$Root,
  [string]$SgdLr = '', [int]$Slots = 3, [int]$SmokeTasks = 0, [string]$Only = ''
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Root | Out-Null
(Get-Process -Id $PID).ProcessorAffinity = 0xFFFF
$env:PYTHONUNBUFFERED = '1'
$S = '--seeds 42 43 44 45 46'
$three = '--kinds free_norm,free_proj,free_fro'
$net = '--kinds free,fro,orth,orth_all --diag-every 10'
$jobs = @(
  @('e1_lr1e-3',        2000, "--group uni --lr 0.001 --kinds clip_1.05,clip_1.1,clip_1.2,clip_1.5,spec_1.2,spec_1.5 $S"),
  @('switch_lr1e-3',    1500, "--group uni --lr 0.001 --kinds rescue,rescue1,release --switch 500 $S"),
  @('mlpo_lr1e-3',      3000, "--group mlpo --lr 0.001 $net $S"),
  @('cnno_lr1e-3',      3000, "--group cnno --lr 0.001 $net $S"),
  @('mlpo_lr3e-4',      3000, "--group mlpo --lr 0.0003 $net $S"),
  @('cnno_lr3e-4',      3000, "--group cnno --lr 0.0003 $net $S"),
  @('fashion_uni',      1500, "--dataset fashion --group uni --lr 0.001 $three $S"),
  @('fashion_mlpo',     1500, "--dataset fashion --group mlpo --lr 0.001 $net $S"),
  @('resetopt_uni',     1000, "--group uni --lr 0.001 --reset-opt $three $S"),
  @('qnn_seed4546',     3000, "--group qnn --lr 0.001 --seeds 45 46"),
  @('depth10_uni',      2000, "--group uni --lr 0.001 --depth 10 $three $S"),
  @('depth60_uni',      1000, "--group uni --lr 0.001 --depth 60 $three $S"),
  @('mlpo4_lr1e-3',     3000, "--group mlpo4 --lr 0.001 $net $S"),
  @('depth10_clip',     2000, "--group uni --lr 0.001 --depth 10 --kinds clip_1.5,clip_2,clip_3,clip_4 $S"),
  @('depth60_clip',     1000, "--group uni --lr 0.001 --depth 60 --kinds clip_1.05,clip_1.1,clip_1.2,clip_1.5 $S")
)
if ($SgdLr) { $jobs += ,@('sgd_uni', 1500, "--group uni --opt sgd --lr $SgdLr $three $S") }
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
