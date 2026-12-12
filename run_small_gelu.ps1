param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [int]$GeluPid = 0
)

$ErrorActionPreference = "Stop"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$Runs = Join-Path $PSScriptRoot "runs"
New-Item -ItemType Directory -Path $Runs -Force | Out-Null
$Log = Join-Path $Runs "suite_$PID.log"

function Write-SuiteStatus([string]$Message) {
    Add-Content -LiteralPath $Log -Encoding ASCII -Value "$(Get-Date -Format s) $Message"
}

function Assert-GpuAvailable {
    $Stats = & nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or $Stats -notmatch '^(\d+),\s*(\d+)$') { throw "GPU stats unavailable" }
    $Free = [int]$Matches[1]
    $Load = [int]$Matches[2]
    $Jobs = @(& nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw "GPU process query failed" }
    Write-SuiteStatus "GPU freeMiB=$Free load=$Load pids=$Jobs"
    if ($Free -lt 10000) { throw "Insufficient free VRAM" }
    foreach ($JobId in $Jobs) {
        if ($GeluPid -le 0 -or [int]$JobId -ne $GeluPid) { throw "Other GPU job detected" }
        $Job = Get-CimInstance Win32_Process -Filter "ProcessId=$GeluPid"
        if ($Job.CommandLine -notlike "*shared_tree_gelu_full_*") { throw "GELU process changed" }
    }
    if (!$Jobs.Count -and $Load -gt 20) { throw "Unidentified GPU load" }
}

try {
    Write-SuiteStatus "START PID=$PID"
    $Cases = @(
        @{Name="A"; Head="nocorr-lowrank"; Rank=6},
        @{Name="B"; Head="nocorr-lowrank"; Rank=5},
        @{Name="C"; Head="samebasis-lowrank"; Rank=4}
    )
    foreach ($Case in $Cases) {
        Assert-GpuAvailable
        Write-SuiteStatus "START $($Case.Name) $($Case.Head) rank=$($Case.Rank)"
        & "$PSScriptRoot\run_shared_tree.ps1" -Python $Python -DataRoot $DataRoot -Activation gelu `
            -Head $Case.Head -Rank $Case.Rank | ForEach-Object { Write-SuiteStatus $_ }
        Write-SuiteStatus "DONE $($Case.Name)"
    }
    Write-SuiteStatus "ALL_DONE"
} catch {
    Write-SuiteStatus "STOP $($_.Exception.Message)"
    throw
}
