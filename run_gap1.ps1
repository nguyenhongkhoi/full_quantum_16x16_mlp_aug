param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Data,
    [int]$Parallel = 6
)
# Overnight queue for gap 1: backbone checks -> job list -> smoke (1 epoch per task) -> all jobs -> summary.
# Exit codes of the Python steps decide; stderr warnings must not stop the script (PowerShell 5.1).
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force "survey_gap1" | Out-Null
$status = "survey_gap1\status.txt"
function Write-Status([string]$text) { Set-Content -Path $status -Value $text -Encoding ascii; Write-Output $text }

function Invoke-Step([string]$name, [string[]]$arguments) {
    Write-Status ("RUNNING " + $name)
    $p = Start-Process -FilePath $Python -ArgumentList $arguments -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput ("survey_gap1\" + $name + ".log") -RedirectStandardError ("survey_gap1\" + $name + ".err")
    if ($p.ExitCode -ne 0) { Write-Status ("FAILED " + $name + " exit " + $p.ExitCode); exit 1 }
}

Invoke-Step "check_backbones" @("diag/check_backbones.py")
Invoke-Step "make_jobs" @("diag/make_jobs.py", "--data-root", $Data)
Invoke-Step "queue" @("diag/run_queue.py", "--smoke-first", "--parallel", "$Parallel")
Write-Status "ALL_DONE"
