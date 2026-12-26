# Run the whole unitary study: 3 circuit runs in parallel + CNN runs. ASCII only.
# Waits for the CIFAR-100 folder first. Re-running resumes from last.pt.
param(
  [Parameter(Mandatory=$true)][string]$Python,
  [Parameter(Mandatory=$true)][string]$Data,
  [Parameter(Mandatory=$true)][string]$Root,
  [int]$Tasks = 3000, [string]$Prefix = '', [string]$DataLog = ''
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Root | Out-Null
(Get-Process -Id $PID).ProcessorAffinity = 0xFFFF
if ($DataLog) {
  while (-not (Select-String -Path $DataLog -Pattern 'DATA_OK' -Quiet)) {
    if (Select-String -Path $DataLog -Pattern 'Error' -Quiet) { 'DATA_ERROR'; exit 1 }
    Start-Sleep 15
  }
}
$jobs = @(
  @('uni_lr1e-3', '0.001',  'uni', 'free_norm,free_proj,free_fro'),
  @('uni_lr3e-4', '0.0003', 'uni', 'free_norm,free_proj'),
  @('uni_lr1e-4', '0.0001', 'uni', 'free_norm,free_proj'),
  @('cnn_lr1e-3', '0.001',  'cnn', 'x'),
  @('cnn_lr5e-3', '0.005',  'cnn', 'x')
)
$p = foreach ($j in $jobs) {
  $a = "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\start.ps1`" -Python `"$Python`" -Data `"$Data`" -Out `"$Root\$Prefix$($j[0])`" -Tasks $Tasks -Lr $($j[1]) -Groups $($j[2]) -Kinds `"$($j[3])`" -Seeds `"42 43 44 45 46`""
  Start-Process powershell -ArgumentList $a -PassThru -WindowStyle Hidden
  Start-Sleep 3
}
"STARTED $($p.Id -join ' ') $(Get-Date)"
$p | Wait-Process
"ALL_DONE $(Get-Date)"
