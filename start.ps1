# Chay cac nhom model lan luot. ASCII only.
# powershell -ExecutionPolicy Bypass -File start.ps1 -Out D:\...\lr5e-3 -Tasks 500 -Lr 0.005
param(
  [string]$Python = 'D:\workspaceq\venv\Scripts\python.exe',
  [string]$Data = 'D:\workspaceq\.cache\cifar100',
  [Parameter(Mandatory=$true)][string]$Out,
  [int]$Tasks = 500, [string]$Lr = '0.005', [string]$Groups = 'mlp,mlp4,qnn',
  [string]$Kinds = 'free_norm,free_proj,free_fro', [string]$Seeds = '42 43 44'
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Out, $Data | Out-Null
$PID | Out-File "$Out\launcher.pid" -Encoding ascii
$env:PYTHONUNBUFFERED = '1'
foreach ($g in $Groups.Split(',')) {
  cmd /c "`"$Python`" `"$PSScriptRoot\run_cifar.py`" --group $g --tasks $Tasks --lr $Lr --epochs 5 --batch 128 --depth 30 --seeds $Seeds --kinds $Kinds --data `"$Data`" --out `"$Out\$g`" >> `"$Out\$g.log`" 2>&1"
  if ($LASTEXITCODE -ne 0) { "ERROR $g exit $LASTEXITCODE" | Out-File "$Out\STATUS.txt" -Append -Encoding ascii; exit 1 }
  "OK $g" | Out-File "$Out\STATUS.txt" -Append -Encoding ascii
}
"ALL_DONE" | Out-File "$Out\STATUS.txt" -Append -Encoding ascii
