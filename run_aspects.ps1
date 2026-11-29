# S1 vs same-size CNN beyond clean accuracy. Runs parts 1 -> 2 -> 3 -> 4 one after another, automatically.
#   1 little data : train S1 and CNN 14 20 (3 lr) on N = 1000 / 5000 train images (val stays 10,000),
#                   10,000 images per epoch (the small set repeated), MNIST + Fashion. CNN runs in parallel
#                   first, then the 4 QCNN runs one at a time.
#   2 attack      : FGSM + PGD-10 L-inf, eps 0.01 0.02 0.05 0.1, first 2,000 val images (existing checkpoints)
#   3 calib       : ECE / MCE / NLL / Brier on the 10,000 val images (existing checkpoints)
#   4 corrupt     : rotation, shift, Gaussian noise, blur, first 5,000 val images (existing checkpoints)
# After each part: a line PART<k>_DONE in the status file and robust_summary.py rewrites robust\summary.md.
# Runs with summary.json and robust JSON files that exist are skipped: running the script again continues.
# GPU only: 2 CPU threads per python, num_workers 0, BelowNormal priority. ASCII only (PowerShell 5.1).
#
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File .\run_aspects.ps1 -Python <venv python.exe>
#   -Parts 2,3,4,1  parts in this order (default 1,2,3,4);  -Smoke  tiny smoke test into runs\_smoke_aspects, robust\_smoke (minutes)
param(
    [string]$Python = "",
    [string]$Device = "cuda",
    [string]$Parts = "1,2,3,4",
    [switch]$Smoke
)
$ErrorActionPreference = "Continue"
# -File passes "2,3,4,1" as one string: split it here
$PartList = @($Parts -split "[,; ]+" | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ })
$R = $PSScriptRoot
Set-Location $R
$py = $Python
if (-not $py) { $py = Join-Path $R ".venv\Scripts\python.exe" }
if (-not (Test-Path $py)) { Write-Host "python not found: $py (pass -Python)"; exit 1 }
$env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "$R\logs" | Out-Null
$tag = if ($Smoke) { "_smoke" } else { "" }
$status = "$R\logs\aspects_status$tag.txt"
$qRuns = if ($Smoke) { "runs\_smoke_aspects" } else { "runs" }
$cRuns = if ($Smoke) { "runs\_smoke_aspects" } else { "runs" }   # relative to classical_cnn
$robust = if ($Smoke) { "robust\_smoke" } else { "robust" }

function Write-Status([string]$m) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    $line | Add-Content -Path $status
    Write-Host $line
}

function Start-Py([string]$name, [string]$workdir, [string[]]$a) {
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $workdir -NoNewWindow -PassThru `
        -RedirectStandardOutput "$R\logs\$name.out.txt" -RedirectStandardError "$R\logs\$name.err.txt"
    $null = $p.Handle
    try { $p.PriorityClass = "BelowNormal" } catch {}
    ("{0} {1} pid={2}" -f (Get-Date -Format s), $name, $p.Id) | Add-Content -Path "$R\logs\pids.txt"
    return $p
}

function Invoke-Py([string]$name, [string]$workdir, [string[]]$a) {
    $p = Start-Py $name $workdir $a
    $p.WaitForExit()
    return $p.ExitCode
}

# ---------------------------------------------------------------- settings
$datasets = @("mnist", "fashion")
$sizes = if ($Smoke) { @(128) } else { @(1000, 5000) }
$epochSamples = if ($Smoke) { "256" } else { "10000" }
$epochs = if ($Smoke) { "1" } else { "50" }
$limit = if ($Smoke) { @("--limit-samples", "256") } else { @() }
$cnnLrs = if ($Smoke) { @("3e-3") } else { @("3e-3", "1e-3", "3e-4") }
$common = @("--seed", "0", "--split-seed", "20260911", "--aug-degrees", "5", "--aug-translate", "0.05",
            "--aug-interpolation", "bilinear", "--batch-size", "64", "--epochs", $epochs, "--patience", "10",
            "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6", "--dropout", "0",
            "--device", $Device, "--num-workers", "0", "--epoch-samples", $epochSamples) + $limit
$s1 = @("--front", "qconv4x3", "--orders", "row", "column", "morton", "--side-level", "32",
        "--expert-head", "samebasis", "--router", "quantum", "--router-source", "encoder", "--router-grid", "4", "4",
        "--router-qubits", "8", "--router-layers", "1", "--router-ansatz", "se", "--router-init-scale", "0.01",
        "--mix", "logits", "--gate-noise", "0", "--balance-weight", "0.01", "--entropy-weight", "0", "--lr", "1e-3")

# Existing checkpoints for parts 2-4 (MAX = model_best_val_acc.pt). CNN: best lr of each size.
$models = @(
    "S1_mnist_s1=runs\mnist_S1_samebasis_seed1\model_best_val_acc.pt",
    "S1_mnist_s2=runs\mnist_S1_samebasis_seed2\model_best_val_acc.pt",
    "CNN1420_mnist=classical_cnn\runs\mnist_w14_20_lr3e-3_seed0\model_best_val_acc.pt",
    "CNN1021_mnist=classical_cnn\runs\mnist_w10_21_lr3e-3_seed0\model_best_val_acc.pt",
    "S1_fashion=runs\fashion_S1_samebasis\model_best_val_acc.pt",
    "M1_fashion=runs\fashion_M1_linear\model_best_val_acc.pt",
    "CNN1420_fashion=classical_cnn\runs\fashion_w14_20_lr3e-3_seed0\model_best_val_acc.pt",
    "CNN1021_fashion=classical_cnn\runs\fashion_w10_21_lr3e-3_seed0\model_best_val_acc.pt",
    "CNN1725_fashion=classical_cnn\runs\fashion_w17_25_lr3e-3_seed0\model_best_val_acc.pt",
    "Std85k_fashion=classical_cnn\runs\fashion_std85k_lr1e-3_seed0\model_best_val_acc.pt"
)
$pairs = @("S1_mnist_s1:CNN1420_mnist", "S1_mnist_s2:CNN1420_mnist", "S1_mnist_s1:CNN1021_mnist",
           "S1_fashion:CNN1420_fashion", "S1_fashion:CNN1021_fashion", "M1_fashion:CNN1725_fashion")
$present = @()
foreach ($m in $models) {
    $path = $m.Split("=", 2)[1]
    if (Test-Path "$R\$path") { $present += $m } else { Write-Status "WARN missing checkpoint $path (skipped)" }
}
if ($Smoke) { $present = @($present | Where-Object { $_ -like "S1_mnist_s1=*" -or $_ -like "CNN1420_mnist=*" }) }

function Update-Summary {
    $a = @(".\robust_summary.py", "--runs", ".\$qRuns", "--cnn-runs", ".\classical_cnn\$cRuns",
           "--robust-dir", ".\$robust", "--out", ".\$robust\summary", "--pair") + $pairs
    $code = Invoke-Py "robust_summary$tag" $R $a
    Write-Status "summary exit=$code -> $robust\summary.md"
}

function Invoke-Robust([string]$part, [string[]]$extra) {
    $a = @(".\robust_eval.py", "--part", $part, "--data-root", ".\mnist_data", "--device", $Device,
           "--out-dir", ".\$robust", "--model") + $present + $extra
    if ($Smoke) { $a += @("--limit", "64", "--pgd-steps", "2", "--eps", "0.05") }
    $code = Invoke-Py "robust_$part$tag" $R $a
    Write-Status "robust $part exit=$code"
    return $code
}

Write-Status ("START parts=" + ($PartList -join ",") + " smoke=$Smoke commit=" + (git log --oneline -1 2>$null))

# ---------------------------------------------------------------- part 1: little data
function Invoke-Part1 {
    Write-Status "PART1 start (little data)"
    $procs = @()
    foreach ($ds in $datasets) { foreach ($n in $sizes) { foreach ($lr in $cnnLrs) {
        $name = "${ds}_w14_20_n${n}_lr${lr}_seed0"
        if (Test-Path "$R\classical_cnn\$cRuns\$name\summary.json") { Write-Status "skip cnn $name"; continue }
        $a = @(".\run_cnn.py", "--dataset", $ds, "--widths", "14", "20", "--lr", $lr, "--weight-decay", "0",
               "--train-samples", "$n", "--data-root", "..\mnist_data", "--out-dir", ".\$cRuns\$name") + $common
        $procs += [pscustomobject]@{ Name = $name; P = (Start-Py "cnn_$name" "$R\classical_cnn" $a) }
        Write-Status "start cnn $name"
    } } }
    foreach ($x in $procs) { $x.P.WaitForExit(); Write-Status "end cnn $($x.Name) exit=$($x.P.ExitCode)" }
    foreach ($n in $sizes) { foreach ($ds in $datasets) {
        $name = "${ds}_S1_n${n}"
        if (Test-Path "$R\$qRuns\$name\summary.json") { Write-Status "skip $name"; continue }
        Write-Status "start $name"
        $a = @(".\train.py", "--dataset", $ds) + $s1 + $common + @("--train-samples", "$n",
               "--data-root", ".\mnist_data", "--out-dir", ".\$qRuns\$name")
        $code = Invoke-Py $name $R $a
        Write-Status "end $name exit=$code"
    } }
    Update-Summary
    Write-Status "PART1_DONE"
}

# ---------------------------------------------------------------- parts 2-4: existing checkpoints
function Invoke-Part2 {
    Write-Status "PART2 start (attack)"
    $null = Invoke-Robust "attack" @("--attack-samples", "2000", "--attack-batch-size", "32", "--eps", "0.01", "0.02",
                                     "0.05", "0.1", "--pgd-steps", "10")
    Update-Summary
    Write-Status "PART2_DONE"
}
function Invoke-Part3 {
    Write-Status "PART3 start (calibration)"
    $null = Invoke-Robust "calib" @("--bins", "15", "--batch-size", "64")
    Update-Summary
    Write-Status "PART3_DONE"
}
function Invoke-Part4 {
    Write-Status "PART4 start (corruptions)"
    $null = Invoke-Robust "corrupt" @("--corrupt-samples", "5000", "--batch-size", "64")
    Update-Summary
    Write-Status "PART4_DONE"
}

# Parts run in the order given, e.g. -Parts 2,3,4,1
foreach ($k in $PartList) {
    switch ($k) { 1 { Invoke-Part1 } 2 { Invoke-Part2 } 3 { Invoke-Part3 } 4 { Invoke-Part4 } default { Write-Status "WARN unknown part $k" } }
}
Write-Status "ALL_DONE"
exit 0
