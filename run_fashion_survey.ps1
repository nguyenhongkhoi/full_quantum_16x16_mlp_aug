param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Data,
    [string]$Out = "survey",
    [string]$Device = "0",
    [switch]$SkipSmoke
)
# Parameter survey on Fashion-MNIST, class-IL 5 tasks x 2 classes, 1000 new images per task.
# Order: smoke test (1 epoch per task, both configs) -> run1 (no old data) -> run2 (60% exemplars) -> summary.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force $Out | Out-Null
$status = Join-Path $Out "status.txt"
function Write-Status([string]$text) { Set-Content -Path $status -Value $text -Encoding ascii; Write-Output $text }

function Invoke-Step([string]$name, [string[]]$arguments) {
    $log = Join-Path $Out ($name + ".log")
    $err = Join-Path $Out ($name + ".err")
    Write-Status ("RUNNING " + $name)
    $p = Start-Process -FilePath $Python -ArgumentList $arguments -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError $err
    Set-Content -Path (Join-Path $Out ($name + ".exit")) -Value $p.ExitCode -Encoding ascii
    if ($p.ExitCode -ne 0) { Write-Status ("FAILED " + $name + " exit " + $p.ExitCode); exit 1 }
}

$gpu = & nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null
Set-Content -Path (Join-Path $Out "gpu_at_start.txt") -Value $gpu -Encoding ascii

if (-not $SkipSmoke) {
    foreach ($run in "run1_no_old", "run2_old60") {
        Invoke-Step ("smoke_" + $run) @("main.py", "--config", "exps/fashion_survey/$run.json", "--data-root", $Data,
            "--out-dir", "$Out/smoke/$run", "--smoke-epochs", "1", "--device", $Device)
    }
    Invoke-Step "smoke_summary" @("diag/summarize_survey.py", "--runs", "run1=$Out/smoke/run1_no_old",
        "run2=$Out/smoke/run2_old60", "--out", "$Out/smoke/summary")
    if (-not (Select-String -Path (Join-Path $Out "smoke_summary.log") -Pattern "SUMMARY_DONE" -Quiet)) {
        Write-Status "FAILED smoke summary"; exit 1
    }
    Write-Output "SMOKE_PASS" | Add-Content (Join-Path $Out "smoke_summary.log")
}

foreach ($run in "run1_no_old", "run2_old60") {
    Invoke-Step $run @("main.py", "--config", "exps/fashion_survey/$run.json", "--data-root", $Data,
        "--out-dir", "$Out/$run", "--device", $Device)
}
Invoke-Step "summary" @("diag/summarize_survey.py", "--runs", "run1=$Out/run1_no_old", "run2=$Out/run2_old60",
    "--out", "$Out/summary")
Write-Status "ALL_DONE"
