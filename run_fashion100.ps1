# Fashion-MNIST, 100 epochs, no early stop (patience 100; ReduceLROnPlateau still halves lr). ASCII only.
#   -Job b2       (RTX 5060 Ti): B2 = S1 + --bond 2 (2-qubit blocks, no redundant conv-pool gate) + scan orders
#                 row morton morton_shift4, 100 epochs  -> runs\fashion_B2_bond2_rmm_ep100
#                 + CNN 15 20 (9,570, same size as B2 9,629) and CNN 14 20 (9,378, same size as S1), lr 3e-3 /
#                 1e-3 / 3e-4, 100 epochs, run in parallel first (a few minutes each).
#   -Job s1resume (RTX 4060 Ti): continue S1 Fashion (4090 run, 50 epochs) up to epoch 100 from
#                 -ResumeFrom <dir with model_last.pt + history.csv>  -> runs\fashion_S1_samebasis_ep100
#   -Smoke        2 epochs on 256 images (output in runs\_smoke_f100), to check the code and the GPU memory.
# Status: logs\fashion100_<job>.txt (lines ... DONE / ALL_DONE). Runs with summary.json are skipped.
# GPU only: 2 CPU threads per python, num_workers 0, BelowNormal; -Affinity 0xFFFF pins to P-cores (hybrid CPUs).
param(
    [Parameter(Mandatory = $true)][ValidateSet("b2", "s1resume")][string]$Job,
    [string]$Python = "",
    [string]$Device = "cuda",
    [string]$ResumeFrom = "",
    [string]$Affinity = "",
    [switch]$Smoke
)
$ErrorActionPreference = "Continue"
$R = $PSScriptRoot
Set-Location $R
$py = $Python
if (-not $py) { $py = Join-Path $R ".venv\Scripts\python.exe" }
if (-not (Test-Path $py)) { Write-Host "python not found: $py (pass -Python)"; exit 1 }
$env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "$R\logs" | Out-Null
$tag = if ($Smoke) { "_smoke" } else { "" }
$status = "$R\logs\fashion100_$Job$tag.txt"
$runs = if ($Smoke) { "runs\_smoke_f100" } else { "runs" }

function Write-Status([string]$m) {
    $line = "{0} [{1}] {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Job, $m
    $line | Add-Content -Path $status
    Write-Host $line
}

function Start-Py([string]$name, [string]$workdir, [string[]]$a) {
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $workdir -NoNewWindow -PassThru `
        -RedirectStandardOutput "$R\logs\$name$tag.out.txt" -RedirectStandardError "$R\logs\$name$tag.err.txt"
    $null = $p.Handle
    try { $p.PriorityClass = "BelowNormal" } catch {}
    if ($Affinity) { try { $p.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) } catch {} }
    ("{0} {1}{2} pid={3}" -f (Get-Date -Format s), $name, $tag, $p.Id) | Add-Content -Path "$R\logs\pids.txt"
    return $p
}

$epochs = if ($Smoke) { "2" } else { "100" }
$limit = if ($Smoke) { @("--limit-samples", "256") } else { @() }
$common = @("--dataset", "fashion", "--seed", "0", "--split-seed", "20260911", "--aug-degrees", "5",
            "--aug-translate", "0.05", "--aug-interpolation", "bilinear", "--batch-size", "64", "--epochs", $epochs,
            "--patience", "100", "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6", "--dropout", "0",
            "--device", $Device, "--num-workers", "0") + $limit
$s1 = @("--front", "qconv4x3", "--side-level", "32", "--expert-head", "samebasis", "--router", "quantum",
        "--router-source", "encoder", "--router-grid", "4", "4", "--router-qubits", "8", "--router-layers", "1",
        "--router-ansatz", "se", "--router-init-scale", "0.01", "--mix", "logits", "--gate-noise", "0",
        "--balance-weight", "0.01", "--entropy-weight", "0", "--lr", "1e-3", "--data-root", ".\mnist_data")

Write-Status ("START smoke=$Smoke commit=" + (git log --oneline -1 2>$null))
$t = Start-Py "test_bond2" $R @(".\test_bond2.py")
$t.WaitForExit()
Write-Status "test_bond2 exit=$($t.ExitCode)"
if ($t.ExitCode -ne 0) { Write-Status "STOP: test_bond2 failed"; exit 1 }

if ($Job -eq "b2") {
    $procs = @()
    foreach ($w in @(@("15", "20"), @("14", "20"))) { foreach ($lr in @("3e-3", "1e-3", "3e-4")) {
        $name = "fashion_w$($w[0])_$($w[1])_lr${lr}_seed0_ep100"
        if (Test-Path "$R\classical_cnn\$runs\$name\summary.json") { Write-Status "skip cnn $name"; continue }
        $a = @(".\run_cnn.py", "--widths", $w[0], $w[1], "--lr", $lr, "--weight-decay", "0",
               "--data-root", "..\mnist_data", "--out-dir", ".\$runs\$name") + $common
        $procs += [pscustomobject]@{ Name = $name; P = (Start-Py "cnn_$name" "$R\classical_cnn" $a) }
        Write-Status "start cnn $name"
    } }
    foreach ($x in $procs) { $x.P.WaitForExit(); Write-Status "end cnn $($x.Name) exit=$($x.P.ExitCode)" }
    $name = "fashion_B2_bond2_rmm_ep100"
    if (Test-Path "$R\$runs\$name\summary.json") { Write-Status "skip $name" } else {
        Write-Status "start $name"
        $a = @(".\train.py", "--bond", "2", "--orders", "row", "morton", "morton_shift4") + $s1 + $common +
             @("--out-dir", ".\$runs\$name")
        $p = Start-Py $name $R $a
        $p.WaitForExit()
        Write-Status "end $name exit=$($p.ExitCode)"
    }
    Write-Status "B2 DONE"
}

if ($Job -eq "s1resume") {
    if (-not $ResumeFrom -or -not (Test-Path "$ResumeFrom\model_last.pt")) { Write-Status "STOP: -ResumeFrom has no model_last.pt"; exit 1 }
    $name = "fashion_S1_samebasis_ep100"
    if (Test-Path "$R\$runs\$name\summary.json") { Write-Status "skip $name" } else {
        $resumeArgs = @("--resume", "$ResumeFrom\model_last.pt")
        $ep = $epochs
        if ($Smoke) { $ep = "52" }   # smoke: 2 epochs past the checkpoint (51, 52) on 256 images
        Write-Status "start $name (resume $ResumeFrom)"
        $a = @(".\train.py", "--orders", "row", "column", "morton") + $s1 + $common + $resumeArgs +
             @("--epochs", $ep, "--out-dir", ".\$runs\$name")
        $p = Start-Py $name $R $a
        $p.WaitForExit()
        Write-Status "end $name exit=$($p.ExitCode)"
    }
    Write-Status "S1RESUME DONE"
}
Write-Status "ALL_DONE"
exit 0
