# One detached queue for one predecessor on one GPU.
param(
    [Parameter(Mandatory=$true)][ValidateSet("F14","F10","Linear","Fusion20")][string]$After,
    [string]$CifarRoot,
    [int]$ExistingQueueId,
    [Parameter(Mandatory=$true)][string]$PreviousRun,
    [Parameter(Mandatory=$true)][int]$LauncherId,
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [ValidateRange(30,900)][int]$PollSeconds = 120
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$Runs = (New-Item -ItemType Directory -Force -Path "$PSScriptRoot\runs").FullName
$Log = "$Runs\queue_$PID.log"
$Plans = @{
    Fusion20 = foreach ($dataset in "fashion","cifar10","svhn") {
        @{Number=$dataset; Head="tensor-fusion"; Rank=20; Hidden=20}
    }
    F14 = @(@{Number=1; Head="tensor-fusion"; Rank=12; Hidden=11})
    F10 = @(@{Number=2; Head="tensor-residual"; Rank=14; Hidden=8},
            @{Number=4; Head="tensor-fusion"; Rank=20; Hidden=20})
    Linear = @(@{Number=3; Head="tensor-fusion"; Rank=16; Hidden=16})
}

function Write-QueueLog([string]$Message) {
    Add-Content -LiteralPath $Log -Encoding ASCII -Value "$(Get-Date -Format s) $Message"
}

function Wait-PreviousRun {
    $status = Join-Path $PreviousRun "status.txt"
    $summary = Join-Path $PreviousRun "summary.json"
    $lines = Get-Content -LiteralPath $status
    if (!($lines -match "START launcher PID=$LauncherId ") -or !($lines -match "mode=full")) {
        throw "Predecessor identity mismatch"
    }
    Write-QueueLog "WAIT $After launcher=$LauncherId dir=$PreviousRun"
    $launcher = Get-Process -Id $LauncherId -ErrorAction SilentlyContinue
    if ($After -eq "Fusion20") {
        $config = (Get-Content -Raw "$PreviousRun\config.json" | ConvertFrom-Json).args
        if ($config.dataset -ne "mnist" -or $config.expert_head -ne "tensor-fusion" -or
            $config.head_rank -ne 20 -or $config.hidden -ne 20) { throw "Expected MNIST Fusion 20x20" }
        Write-QueueLog "WAIT MAX val_acc >= 0.9870"
    }
    while ($true) {
        $last = Get-Content -LiteralPath $status -Tail 1
        if ($After -eq "Fusion20") {
            $history = Join-Path $PreviousRun "history.csv"
            if (Test-Path $history) {
                $hit = Import-Csv $history | Where-Object { $_.val_acc -match '^0\.\d+$|^1(\.0+)?$' -and
                    [double]$_.val_acc -ge 0.987 } | Select-Object -First 1
                if ($hit) {
                    Write-QueueLog "QUALIFIED epoch=$($hit.epoch) val_acc=$($hit.val_acc)"
                    return
                }
            }
        }
        if ($last -match " ALL_DONE$") {
            $result = Get-Content -Raw -LiteralPath $summary | ConvertFrom-Json
            if ($result.total_epochs -lt 1) { throw "Incomplete summary" }
            if ($After -eq "Fusion20" -and $result.best_val_acc -lt 0.987) {
                Write-QueueLog "BELOW_THRESHOLD max=$($result.best_val_acc)"
                return $false
            }
            Write-QueueLog "PREVIOUS_DONE $After epochs=$($result.total_epochs)"
            return
        }
        if ($last -match " STOP ") { throw "Predecessor stopped" }
        if (!$launcher -or $launcher.HasExited) {
            if ((Get-Content -LiteralPath $status -Tail 1) -match " ALL_DONE$") { continue }
            throw "Launcher exited without ALL_DONE"
        }
        Start-Sleep -Seconds $PollSeconds
    }
}

function Wait-IdleGpu {
    $attempt = 0
    while ($true) {
        $stats = & nvidia-smi -i 0 "--query-gpu=memory.free,utilization.gpu" "--format=csv,noheader,nounits"
        if ($LASTEXITCODE -or $stats -notmatch '^(\d+),\s*(\d+)$') { throw "GPU stats unavailable" }
        $free = [int]$Matches[1]
        $load = [int]$Matches[2]
        $table = & nvidia-smi -i 0
        if ($LASTEXITCODE -or !($table -match 'Processes:')) { throw "GPU process query failed" }
        # WDDM can include graphics-only processes in --query-compute-apps.
        $compute = @($table | Where-Object { $_ -match '\s\d+\s+(C|C\+G|M\+C)\s' })
        $apps = @(& nvidia-smi -i 0 --query-compute-apps=pid "--format=csv,noheader,nounits")
        if ($LASTEXITCODE) { throw "GPU PID query failed" }
        $workers = @(Get-Process -Name python,pythonw -ErrorAction SilentlyContinue |
            Where-Object { $apps -contains [string]$_.Id })
        $info = "freeMiB=$free load=$load compute=$($compute.Count) python=$($workers.Count)"
        if ($free -ge 4500 -and $load -le 20 -and !$compute.Count -and !$workers.Count) {
            Write-QueueLog "GPU_READY $info"
            return
        }
        if ($attempt % 15 -eq 0) { Write-QueueLog "WAIT_GPU $info" }
        $attempt++
        Start-Sleep -Seconds $PollSeconds
    }
}

$lock = $null
try {
    $lock = [IO.File]::Open("$Runs\queue_$After.lock", "OpenOrCreate", "ReadWrite", "None")
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $cases = $Plans[$After]
    Write-QueueLog "START PID=$PID cases=$($cases.Number -join ',')"
    if ((Wait-PreviousRun) -eq $false) { return }
    if ($After -eq "Fusion20" -and $ExistingQueueId) {
        $existing = Get-Process -Id $ExistingQueueId -ErrorAction SilentlyContinue
        if ($existing) {
            Write-QueueLog "WAIT existing GPU queue PID=$ExistingQueueId"
            $existing.WaitForExit()
        }
    }
    foreach ($case in $cases) {
        Wait-IdleGpu
        Write-QueueLog "START case=$($case.Number) $($case.Head) r=$($case.Rank) h=$($case.Hidden)"
        $options = @{Python=$Python; DataRoot=$DataRoot; Activation="gelu"; Head=$case.Head; Rank=$case.Rank; Hidden=$case.Hidden}
        if ($After -eq "Fusion20") {
            $options.Dataset = $case.Number
            if ($case.Number -eq "cifar10") {
                $options.DataRoot = (Resolve-Path -LiteralPath $CifarRoot).Path
            }
            if ($case.Number -eq "svhn") {
                $options.DataRoot = (New-Item -ItemType Directory -Force -Path "$Runs\svhn_data").FullName
                $env:TEMP = (New-Item -ItemType Directory -Force -Path "$Runs\_tmp").FullName
                $env:TMP = $env:TEMP
                $env:PIP_CACHE_DIR = "$Runs\pip_cache"
                $env:PYTHONPATH = "$Runs\svhn_deps"
                & $Python -c "import scipy.io"
                if ($LASTEXITCODE) {
                    Write-QueueLog "Installing local scipy wheel for SVHN"
                    & $Python -m pip install --only-binary=:all: --no-deps --target $env:PYTHONPATH scipy
                    if ($LASTEXITCODE) { throw "SVHN dependency installation failed" }
                    & $Python -c "import scipy.io"
                    if ($LASTEXITCODE) { throw "SVHN dependency unavailable" }
                    Wait-IdleGpu
                }
            }
        }
        & "$PSScriptRoot\run_shared_tree.ps1" @options | ForEach-Object { Write-QueueLog $_ }
        Write-QueueLog "DONE case=$($case.Number)"
    }
    Write-QueueLog "ALL_DONE"
} catch {
    Write-QueueLog "STOP $($_.Exception.Message)"
    throw
} finally {
    if ($lock) { $lock.Dispose() }
}
