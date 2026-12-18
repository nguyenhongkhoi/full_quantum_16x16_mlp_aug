param(
    [Parameter(Mandatory)][ValidateSet("qcnn-s1","qcnn-fusion20")][string]$Backbone,
    [ValidateSet("both","original","project")][string]$Mode = "both",
    [switch]$Fast,
    [int]$WaitForPid = 0,
    [string]$PreparedRoot, [string]$DataRoot, [string]$BasePython
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$Attempt = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$Status = Join-Path $Root "status_$Attempt.txt"
$Mammoth = Join-Path $Root "mammoth"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:TEMP = Join-Path $Root "_tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $Root "_pip_cache"
$env:TORCH_HOME = Join-Path $Root "_torch"
$env:HF_HOME = Join-Path $Root "_hf"
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
if (!$DataRoot) { $DataRoot = Join-Path $Root "data" }
$env:FASHION_ROOT = $DataRoot

function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Encoding ascii -Value "$(Get-Date -Format s) $Message"
}

function Confirm-Gpu {
    $Usage = & nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
    Write-Status "GPU util,freeMiB=$Usage"
    if ($LASTEXITCODE -ne 0 -or $Usage -notmatch '^(\d+),\s*(\d+)$') { throw "GPU query failed" }
    if ([int]$Matches[1] -gt 10 -or [int]$Matches[2] -lt 6500) { throw "GPU busy or insufficient memory" }
}

function Invoke-Experiment([string]$Strength, [int]$Tasks, [string]$Variant = "standard") {
    Confirm-Gpu
    $Name = "$($Backbone.Replace('-',''))_p$($Strength.Replace('.',''))_t$($Tasks)_$Attempt"
    if ($Variant -ne "standard") { $Name = "${Variant}_$Name" }
    if ($Fast) { $Name = "fast_$Name" }
    $env:FASHION_RUN = $Name
    $Options = @("run_mammoth.py","--name",$Name,"--end_at",$Tasks,"--dataset","rot-fashion",
        "--backbone",$Backbone,"--model","er-project","--projection_strength",$Strength,
        "--optimizer","adam","--lr","1e-3","--batch_size","32","--n_epochs","1",
        "--seed","0","--device","cuda:0","--validation","10","--validation_mode","complete",
        "--enable_other_metrics","1","--num_workers","0","--buffer_size","5120","--minibatch_size","32")
    $Options += @("--variant",$Variant)
    if ($Tasks -eq 2) { $Options += @("--debug_mode","1") }
    $Log = "logs\log_$Name.txt"
    $JobProcess = Start-Process -FilePath $Python -ArgumentList $Options -WorkingDirectory $Mammoth -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Root\$Name.out" -RedirectStandardError "$Root\$Name.err"
    $null = $JobProcess.Handle
    Write-Status "RUN PID=$($JobProcess.Id) log=mammoth\$Log args=$Options"
    $JobProcess.WaitForExit()
    if ($JobProcess.ExitCode -ne 0 -or !(Select-String -LiteralPath $Log -Pattern "Accuracy for $Tasks task" -Quiet)) {
        throw "Failed $Name exit=$($JobProcess.ExitCode)"
    }
    Write-Status "DONE $Name"
}

try {
    Write-Status "START PID=$PID $Backbone $Mode"
    if ($WaitForPid) {
        Write-Status "WAIT PID=$WaitForPid"
        Wait-Process -Id $WaitForPid -ErrorAction SilentlyContinue
        $IdleChecks = 0
        while ($IdleChecks -lt 2) {
            $Usage = & nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
            if ($LASTEXITCODE -ne 0 -or $Usage -notmatch '^(\d+),\s*(\d+)$') { throw "GPU query failed" }
            if ([int]$Matches[1] -le 5 -and [int]$Matches[2] -ge 10000) {
                $IdleChecks++
            } else {
                Write-Status "WAIT_GPU $Usage"
                $IdleChecks = 0
            }
            if ($IdleChecks -lt 2) { Start-Sleep -Seconds 90 }
        }
    }
    Confirm-Gpu
    if ($PreparedRoot) {
        $Python = Join-Path $PreparedRoot ".venv\Scripts\python.exe"
        if (!(Test-Path "$Mammoth\main.py")) {
            & robocopy.exe "$PreparedRoot\mammoth" $Mammoth /E /XJ /R:1 /W:1 /NP /NFL /NDL /XD logs checkpoints results __pycache__ data /XF *.pt *.pth *.ckpt
            if ($LASTEXITCODE -ge 8) { throw "Mammoth copy failed" }
        }
    } else {
        $Python = Join-Path $Root ".venv\Scripts\python.exe"
        Write-Status "SETUP"
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$Root\setup.ps1" -BasePython $BasePython -SkipTest -NoSystemInstall
        if ($LASTEXITCODE -ne 0) { throw "Setup failed" }
    }
    Copy-Item "$Root\mammoth_files\*" $Mammoth -Recurse -Force
    Set-Location $Mammoth
    Confirm-Gpu
    & $Python probe_fashion.py
    if ($LASTEXITCODE -ne 0) { throw "Probe failed" }
    Write-Status "READY"
    $env:FASHION_FAST = [int]$Fast.IsPresent
    if ($Fast) {
        Invoke-Experiment "0.5" 2 "drop"
        Invoke-Experiment "1.0" 2 "agem"
        Invoke-Experiment "0.0" 2 "penalty"
        Invoke-Experiment "0.5" 2 "adaptive"
    } else {
        Invoke-Experiment "0.5" 2
    }
    Write-Status "SMOKE_PASS"
    if ($Fast) {
        Invoke-Experiment "0.0" 5
        Invoke-Experiment "0.5" 5
        Invoke-Experiment "0.5" 5 "adaptive"
        Invoke-Experiment "0.5" 5 "drop"
        Invoke-Experiment "0.0" 5 "penalty"
        Invoke-Experiment "1.0" 5 "agem"
    } else {
        if ($Mode -ne "project") { Invoke-Experiment "0.0" 20 }
        if ($Mode -ne "original") { Invoke-Experiment "0.5" 20 }
    }
    & $Python export_mammoth_logs.py
    if ($LASTEXITCODE -ne 0) { throw "Export failed" }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
}
