# S1 (the locked model, unchanged) + same-size classical CNNs on a new dataset. ASCII only.
#   -Dataset cifar10 | svhn   (color 32x32 -> grayscale when loaded -> models resize to 16x16 as for MNIST)
#   Split: 10,000 validation (fixed permutation, split-seed 20260911) from the official train set, rest = train
#   (cifar10 40,000 / 10,000; svhn 63,257 / 10,000, "extra" not used). Same aug (rotate 5 deg, shift 0.05),
#   Adam, ReduceLROnPlateau, early stop (patience 10), max 50 epochs, dropout 0, seed 0 as the MNIST / Fashion runs.
#   Order: download the dataset once -> 7 CNN in parallel (14 20 and 10 21 x lr 3e-3 / 1e-3 / 3e-4, Std85k lr 1e-3)
#   -> S1 (one QCNN at a time) -> runs\<ds>_S1_samebasis.
#   -Smoke: 2 epochs on 256 images (output runs\_smoke_nd, classical_cnn\runs\_smoke_nd).
# Status: logs\newdata_<ds>.txt (lines ... DONE / ALL_DONE). Runs with summary.json are skipped (rerun = continue).
# GPU only: 2 CPU threads per python, num_workers 0, BelowNormal; -Affinity 0xFFFF pins to P-cores (hybrid CPUs).
param(
    [Parameter(Mandatory = $true)][ValidateSet("cifar10", "svhn")][string]$Dataset,
    [string]$Python = "",
    [string]$Device = "cuda",
    [string]$Affinity = "",
    [switch]$SkipCnn,
    [switch]$Smoke
)
$ErrorActionPreference = "Continue"
$Root = $PSScriptRoot
Set-Location $Root
$py = $Python
if (-not $py) { $py = Join-Path $Root ".venv\Scripts\python.exe" }
if (-not (Test-Path $py)) { Write-Host "python not found: $py (pass -Python)"; exit 1 }
$env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "$Root\logs" | Out-Null
$tag = if ($Smoke) { "_smoke" } else { "" }
$status = "$Root\logs\newdata_$Dataset$tag.txt"
$runs = if ($Smoke) { "runs\_smoke_nd" } else { "runs" }

function Write-St([string]$m) {
    $line = "{0} [{1}] {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Dataset, $m
    $line | Add-Content -Path $status
    Write-Host $line
}

function Start-Py([string]$name, [string]$workdir, [string[]]$argList) {
    $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $workdir -NoNewWindow -PassThru `
        -RedirectStandardOutput "$Root\logs\$name$tag.out.txt" -RedirectStandardError "$Root\logs\$name$tag.err.txt"
    $null = $p.Handle
    try { $p.PriorityClass = "BelowNormal" } catch {}
    if ($Affinity) { try { $p.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) } catch {} }
    ("{0} {1}{2} pid={3} launcher={4}" -f (Get-Date -Format s), $name, $tag, $p.Id, $PID) | Add-Content -Path "$Root\logs\pids.txt"
    return $p
}

$epochs = if ($Smoke) { "2" } else { "50" }
$limit = if ($Smoke) { @("--limit-samples", "256") } else { @() }
$common = @("--dataset", $Dataset, "--seed", "0", "--split-seed", "20260911", "--aug-degrees", "5",
            "--aug-translate", "0.05", "--aug-interpolation", "bilinear", "--batch-size", "64", "--epochs", $epochs,
            "--patience", "10", "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6", "--dropout", "0",
            "--device", $Device, "--num-workers", "0") + $limit
$s1 = @("--front", "qconv4x3", "--orders", "row", "column", "morton", "--side-level", "32",
        "--expert-head", "samebasis", "--router", "quantum", "--router-source", "encoder", "--router-grid", "4", "4",
        "--router-qubits", "8", "--router-layers", "1", "--router-ansatz", "se", "--router-init-scale", "0.01",
        "--mix", "logits", "--gate-noise", "0", "--balance-weight", "0.01", "--entropy-weight", "0", "--lr", "1e-3",
        "--data-root", ".\mnist_data")

Write-St ("START smoke=$Smoke pid=$PID commit=" + (git log --oneline -1 2>$null))
# 1. download once (7 parallel CNN processes downloading at the same time can corrupt the files)
$d = Start-Py "download_$Dataset" $Root @(".\download_data.py", "--dataset", $Dataset, "--data-root", ".\mnist_data")
$d.WaitForExit()
Write-St "download exit=$($d.ExitCode)"
if ($d.ExitCode -ne 0) { Write-St "STOP: download failed"; exit 1 }

# 2. classical CNNs in parallel
if (-not $SkipCnn) {
    $jobs = @()
    foreach ($w in @(@("14", "20"), @("10", "21"))) { foreach ($lr in @("3e-3", "1e-3", "3e-4")) {
        $jobs += [pscustomobject]@{ Name = "${Dataset}_w$($w[0])_$($w[1])_lr${lr}_seed0"; Extra = @("--widths", $w[0], $w[1], "--lr", $lr) }
    } }
    $jobs += [pscustomobject]@{ Name = "${Dataset}_std85k_lr1e-3_seed0"; Extra = @("--arch", "standard", "--preset", "std85k", "--lr", "1e-3") }
    $procs = @()
    foreach ($j in $jobs) {
        if (Test-Path "$Root\classical_cnn\$runs\$($j.Name)\summary.json") { Write-St "skip cnn $($j.Name)"; continue }
        $a = @(".\run_cnn.py") + $j.Extra + @("--weight-decay", "0", "--data-root", "..\mnist_data",
               "--out-dir", ".\$runs\$($j.Name)") + $common
        $procs += [pscustomobject]@{ Name = $j.Name; P = (Start-Py "cnn_$($j.Name)" "$Root\classical_cnn" $a) }
        Write-St "start cnn $($j.Name)"
    }
    foreach ($x in $procs) { $x.P.WaitForExit(); Write-St "end cnn $($x.Name) exit=$($x.P.ExitCode)" }
}

# 3. S1 (QCNN), alone
$name = "${Dataset}_S1_samebasis"
if (Test-Path "$Root\$runs\$name\summary.json") { Write-St "skip $name" } else {
    Write-St "start $name"
    $a = @(".\train.py") + $s1 + $common + @("--out-dir", ".\$runs\$name")
    $p = Start-Py $name $Root $a
    $p.WaitForExit()
    Write-St "end $name exit=$($p.ExitCode)"
}
Write-St "ALL_DONE"
exit 0
