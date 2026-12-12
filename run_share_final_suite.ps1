# Wait for the current router ablations, then run the remaining S1 experiments sequentially.
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [Parameter(Mandatory=$true)][string]$DependsOnRun,
    [Parameter(Mandatory=$true)][int]$DependsOnPid,
    [string]$ContinueUniformAfter,
    [int]$PreviousSuitePid
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root
$Runs = (New-Item -ItemType Directory -Path (Join-Path $Root "runs") -Force).FullName
$Attempt = Join-Path $Runs ("share_final_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
New-Item -ItemType Directory -Path $Attempt | Out-Null
$Status = Join-Path $Attempt "status.txt"
$Report = Join-Path $Attempt "comparison.csv"
$Rows = [Collections.Generic.List[object]]::new()
$Failed = [Collections.Generic.List[string]]::new()
$Invariant = [Globalization.CultureInfo]::InvariantCulture
$env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $Attempt "_tmp")).FullName
$env:TMP = $env:TEMP
$env:TORCH_HOME = Join-Path $Attempt "_torch_cache"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" -Encoding ASCII
}

function Confirm-IdleGpu {
    $Gpu = @(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $Gpu.Count -ne 1 -or $Gpu[0] -notmatch '^\s*(\d+),\s*(\d+)\s*$') {
        throw "Could not verify GPU 0 status"
    }
    $Util = [int]$Matches[1]
    $Memory = [int]$Matches[2]
    $Apps = @(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw "Could not verify CUDA processes" }
    Write-Status "GPU 0 preflight: utilization=$Util% memory=${Memory}MiB"
    if ($Util -gt 5 -or $Memory -gt 1024 -or ($Apps | Where-Object { $_ -match '^\s*\d+\s*$' })) {
        throw "GPU 0 is busy; no new training started"
    }
}

function Invoke-Step([string]$Name, [string[]]$Arguments) {
    Confirm-IdleGpu
    $Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Attempt "$Name.out.txt") `
        -RedirectStandardError (Join-Path $Attempt "$Name.err.txt") -PassThru
    $null = $Process.Handle
    Write-Status "RUN $Name PID=$($Process.Id)"
    $Process.WaitForExit()
    Write-Status "EXIT $Name code=$($Process.ExitCode)"
    return $Process.ExitCode
}

function Add-Result([string]$Name, [string]$Type, [int]$Free, [double]$Max, $Ck, $MaxEpoch, $CkEpoch, [string]$Source) {
    $CkPct = if ($null -ne $Ck) { [math]::Round(100 * $Ck, 4) }
    $Rows.Add([pscustomobject][ordered]@{
        variant = $Name
        stage = $Type
        free = $Free
        max_val_pct = [math]::Round(100 * $Max, 4)
        ck_val_pct = $CkPct
        max_epoch = $MaxEpoch
        ck_epoch = $CkEpoch
        delta_max_vs_s1_pp = [math]::Round(100 * ($Max - [double]$Baseline.best_val_acc), 4)
        source = $Source
    })
    $Rows | Export-Csv -LiteralPath $Report -NoTypeInformation -Encoding UTF8
}

function Add-TrainingResult([string]$Name, [string]$Type, [string]$Directory, [int]$ExpectedFree) {
    $File = Join-Path $Directory "summary.json"
    $Result = Get-Content -LiteralPath $File -Raw | ConvertFrom-Json
    if ($Result.param_counts.total_free -ne $ExpectedFree -or $Result.total_epochs -lt 1) {
        throw "Unexpected FREE count or empty training result in $File"
    }
    Add-Result $Name $Type $ExpectedFree $Result.best_val_acc $Result.ck_val_acc `
        $Result.best_acc_epoch $Result.best_loss_epoch $File
    return $Result
}

function Train-One([string]$Name, [string]$Type, [string[]]$Options, [int]$ExpectedFree) {
    $Folder = Join-Path $Attempt $Name
    $Arguments = $Common + $Options + @("--out-dir", ('"' + $Folder + '"'))
    $Exit = Invoke-Step $Name $Arguments
    if (($Exit -ne 0) -or -not (Test-Path -LiteralPath (Join-Path $Folder "summary.json"))) {
        $Failed.Add($Name)
        return
    }
    $null = Add-TrainingResult $Name $Type $Folder $ExpectedFree
}

function Wait-ForLauncher([int]$LauncherId, [string]$StatusPath) {
    Write-Status "WAIT prerequisite PID=$LauncherId status=$StatusPath"
    while ((Get-Process -Id $LauncherId -ErrorAction SilentlyContinue) -and
           -not (Select-String -LiteralPath $StatusPath -Pattern ' (ALL_DONE|STOP)( |$)' -Quiet)) {
        Start-Sleep -Seconds 120
    }
}

try {
    Write-Status "START launcher PID=$PID"
    (Get-Process -Id $PID).PriorityClass = "BelowNormal"
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $DependsOnRun = (Resolve-Path -LiteralPath $DependsOnRun).Path
    $DependencyStatus = Join-Path $DependsOnRun "status.txt"
    $BaselineDir = Split-Path -Parent $Checkpoint
    $Baseline = Get-Content -LiteralPath (Join-Path $BaselineDir "summary.json") -Raw | ConvertFrom-Json
    $null = Add-TrainingResult "s1_original" "reference" $BaselineDir 9389
    $Common = @("train.py", "--dataset", "mnist", "--front", "qconv4x3", "--front-readout", "linear",
                "--orders", "row", "column", "morton", "--side-level", "32", "--bond", "1",
                "--expert-head", "samebasis", "--dropout", "0", "--mix", "logits", "--share-final",
                "--entropy-weight", "0", "--gate-noise", "0", "--aug-degrees", "5", "--aug-translate", "0.05",
                "--aug-interpolation", "bilinear", "--batch-size", "64", "--weight-decay", "0",
                "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6", "--seed", "1",
                "--split-seed", "20260911", "--device", "cuda:0", "--num-workers", "0",
                "--data-root", ('"' + $DataRoot + '"'))
    $Full = @("--epochs", "50", "--patience", "10", "--lr", "1e-3")

    if ($ContinueUniformAfter) {
        if ($PreviousSuitePid -lt 1) { throw "Provide the PID of the previous launcher" }
        $PreviousRun = (Resolve-Path -LiteralPath $ContinueUniformAfter).Path
        $null = Add-TrainingResult "no_router_uniform" "full_train" (Join-Path $DependsOnRun "uniform") 9066
        Wait-ForLauncher $PreviousSuitePid (Join-Path $PreviousRun "status.txt")
        $PreviousReport = Join-Path $PreviousRun "comparison.csv"
        $Seen = @($Rows | ForEach-Object variant)
        if (Test-Path -LiteralPath $PreviousReport -PathType Leaf) {
            foreach ($Row in (Import-Csv -LiteralPath $PreviousReport)) {
                if ($Row.variant -notin $Seen) { $Rows.Add($Row) }
            }
        }
        $Combined = Join-Path $PreviousRun "share_final_no_router_full"
        if (Test-Path -LiteralPath (Join-Path $Combined "summary.json") -PathType Leaf) {
            $Rows | Export-Csv -LiteralPath $Report -NoTypeInformation -Encoding UTF8
            Write-Status "SKIP share_final_no_router_full; previous launcher already completed it"
        } else {
            $Options = @("--router", "none", "--balance-weight", "0") + $Full
            Train-One "share_final_no_router_full" "full_train" $Options 7786
        }
        if ($Failed.Count) { throw "Incomplete stages: $($Failed -join ', ')" }
        Write-Status "ALL_DONE"
        return
    }

    Wait-ForLauncher $DependsOnPid $DependencyStatus
    $UseNoRouter = $false
    if (Select-String -LiteralPath $DependencyStatus -Pattern ' ALL_DONE$' -Quiet) {
        $Uniform = Add-TrainingResult "no_router_uniform" "full_train" (Join-Path $DependsOnRun "uniform") 9066
        $Fixed = Add-TrainingResult "no_router_fixed" "full_train" (Join-Path $DependsOnRun "fixed") 9066
        $NoRouter = @("--router", "none", "--balance-weight", "0")
        $Choice = "uniform"
        if ([math]::Round(100 * ([double]$Fixed.best_val_acc - [double]$Uniform.best_val_acc), 4) -ge 0.30) {
            $WeightsFile = Join-Path $DependsOnRun "fixed_weights.json"
            $GateEstimate = Get-Content -LiteralPath $WeightsFile -Raw | ConvertFrom-Json
            $Weights = @($GateEstimate.weights | ForEach-Object { ([double]$_).ToString("R", $Invariant) })
            if (($GateEstimate.orders -join " ") -ne "row column morton" -or $Weights.Count -ne 3) {
                throw "Invalid fixed gate artifacts"
            }
            $NoRouter += @("--fixed-gate-weights") + $Weights
            $Choice = "fixed"
        }
        $UseNoRouter = $true
        Write-Status "READY prerequisite finished; no-router recipe=$Choice"
    } else {
        $Failed.Add("share_final_no_router_full")
        Write-Status "SKIP share_final_no_router_full; prerequisite did not complete both no-router baselines"
    }

    $ProbeDir = Join-Path $Attempt "probe"
    $ProbeArgs = @("probe_shared_final.py", "--checkpoint", ('"' + $Checkpoint + '"'),
                    "--data-root", ('"' + $DataRoot + '"'), "--out-dir", ('"' + $ProbeDir + '"'),
                    "--device", "cuda:0", "--batch-size", "64")
    $ProbeExit = Invoke-Step "probe" $ProbeArgs
    $ProbeJson = Join-Path $ProbeDir "probe.json"
    $Transfer = Join-Path $ProbeDir "selected_transfer.pt"
    $Routed = @("--router", "quantum", "--router-source", "encoder", "--router-grid", "4", "4",
                "--router-qubits", "8", "--router-layers", "1", "--router-ansatz", "se",
                "--router-init-scale", "0.01", "--balance-weight", "0.01")
    if ($ProbeExit -eq 0 -and (Test-Path -LiteralPath $ProbeJson) -and (Test-Path -LiteralPath $Transfer)) {
        $Probe = Get-Content -LiteralPath $ProbeJson -Raw | ConvertFrom-Json
        foreach ($Measurement in $Probe.measurements) {
            Add-Result "probe_$($Measurement.name)" "checkpoint_eval" $Measurement.total_free `
                $Measurement.val_acc $null $null $null $ProbeJson
        }
        Write-Status "PROBE winner=$($Probe.winner)"
        Train-One "share_final_finetune" "finetune" ($Routed + @("--epochs", "5", "--patience", "5",
                  "--lr", "3e-4", "--init-from", ('"' + $Transfer + '"'))) 8109
    } else {
        $Failed.Add("probe")
        Write-Status "SKIP share_final_finetune; checkpoint probe failed"
    }
    Train-One "share_final_routed_full" "full_train" ($Routed + $Full) 8109
    if ($UseNoRouter) {
        Train-One "share_final_no_router_full" "full_train" ($NoRouter + $Full) 7786
    }
    if ($Failed.Count) { throw "Incomplete stages: $($Failed -join ', ')" }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
}
