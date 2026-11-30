# PaperCNN (Architecture 3 of Kadam et al. 2020: three 2x2 convs, no BatchNorm, dropout 0.25, FC 64) at 16x16.
# Two sizes: paper9k (9,356, same size as S1 9,389) and paper85k (85,810, same size as std85k 84,754).
# MNIST + Fashion, lr 3e-3 / 1e-3 / 3e-4, seed 0, same runner as every other CNN (aug, ReduceLROnPlateau,
# early stop 10). All runs in parallel (small CNNs), 1 CPU thread each, BelowNormal. ASCII only.
# Status: logs\paper_status.txt (ALL_DONE at the end). Runs with summary.json are skipped.
#   powershell -ExecutionPolicy Bypass -File .\run_paper.ps1 -Python <python.exe>
#   -Smoke: 2 epochs on 256 images, output runs\_smoke_paper
param(
    [string]$Python = "",
    [string]$Device = "cuda",
    [string]$Datasets = "mnist,fashion",
    [string]$Presets = "paper9k,paper85k",
    [string]$Lrs = "3e-3,1e-3,3e-4",
    [switch]$Smoke
)
$ErrorActionPreference = "Continue"
$R = $PSScriptRoot
Set-Location $R
$py = $Python
if (-not $py) { $py = Join-Path (Split-Path $R -Parent) ".venv\Scripts\python.exe" }
if (-not (Test-Path $py)) { Write-Host "python not found: $py (pass -Python)"; exit 1 }
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "$R\logs" | Out-Null
$tag = if ($Smoke) { "_smoke" } else { "" }
$status = "$R\logs\paper_status$tag.txt"
$runs = if ($Smoke) { "runs\_smoke_paper" } else { "runs" }

function Write-Status([string]$m) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    $line | Add-Content -Path $status
    Write-Host $line
}

$epochs = if ($Smoke) { "2" } else { "50" }
$limit = if ($Smoke) { @("--limit-samples", "256") } else { @() }
Write-Status ("START smoke=$Smoke commit=" + (git log --oneline -1 2>$null))
$procs = @()
foreach ($ds in ($Datasets -split ",")) { foreach ($pr in ($Presets -split ",")) { foreach ($lr in ($Lrs -split ",")) {
    $name = "${ds}_${pr}_lr${lr}_seed0"
    if (Test-Path "$R\$runs\$name\summary.json") { Write-Status "skip $name"; continue }
    $a = @(".\run_cnn.py", "--arch", "paper", "--preset", $pr, "--dataset", $ds, "--lr", $lr, "--seed", "0",
           "--dropout", "0.25", "--weight-decay", "0", "--aug-degrees", "5", "--aug-translate", "0.05",
           "--aug-interpolation", "bilinear", "--batch-size", "64", "--epochs", $epochs, "--patience", "10",
           "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6", "--split-seed", "20260911",
           "--device", $Device, "--num-workers", "0", "--data-root", "..\mnist_data", "--out-dir", ".\$runs\$name") + $limit
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $R -NoNewWindow -PassThru `
        -RedirectStandardOutput "$R\logs\$name$tag.out.txt" -RedirectStandardError "$R\logs\$name$tag.err.txt"
    $null = $p.Handle
    try { $p.PriorityClass = "BelowNormal" } catch {}
    ("{0} {1}{2} pid={3}" -f (Get-Date -Format s), $name, $tag, $p.Id) | Add-Content -Path "$R\logs\pids.txt"
    $procs += [pscustomobject]@{ Name = $name; P = $p }
    Write-Status "start $name"
} } }
foreach ($x in $procs) { $x.P.WaitForExit(); Write-Status "end $($x.Name) exit=$($x.P.ExitCode)" }
Write-Status "ALL_DONE"
exit 0
