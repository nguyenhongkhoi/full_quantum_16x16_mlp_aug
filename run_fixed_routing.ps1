# Estimate static weights once, then train the uniform and fixed-weight S1 variants on one GPU.
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$DataRoot
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root
$Tag = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$Attempt = Join-Path $Root "runs\fixed_routing_$Tag"
New-Item -ItemType Directory -Path $Attempt -Force | Out-Null
$Status = Join-Path $Attempt "status.txt"
$env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $Attempt "_tmp")).FullName
$env:TMP = $env:TEMP
$env:TORCH_HOME = Join-Path $Attempt "_torch_cache"
$env:PIP_CACHE_DIR = Join-Path $Attempt "_pip_cache"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" -Encoding ASCII
}

function Invoke-Step([string]$Name, [string[]]$Arguments) {
    $Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Attempt "$Name.out.txt") `
        -RedirectStandardError (Join-Path $Attempt "$Name.err.txt") -PassThru
    $null = $Process.Handle
    Write-Status "RUN $Name PID=$($Process.Id)"
    $Process.WaitForExit()
    Write-Status "EXIT $Name code=$($Process.ExitCode)"
    return $Process.ExitCode
}

try {
    Write-Status "START launcher PID=$PID"
    (Get-Process -Id $PID).PriorityClass = "BelowNormal"
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $GateFile = Join-Path $Attempt "fixed_weights.json"
    $EstimateArgs = @("estimate_fixed_gates.py", "--checkpoint", ('"' + $Checkpoint + '"'),
                      "--data-root", ('"' + $DataRoot + '"'), "--output", ('"' + $GateFile + '"'),
                      "--device", "cuda:0", "--batch-size", "64")
    if ((Invoke-Step "estimate" $EstimateArgs) -ne 0) { throw "Weight estimation failed" }
    $Estimate = Get-Content -LiteralPath $GateFile -Raw | ConvertFrom-Json
    if ($Estimate.dataset -ne "mnist" -or $Estimate.split_seed -ne 20260911 -or
        $Estimate.samples -ne 50000 -or ($Estimate.orders -join " ") -ne "row column morton") {
        throw "Checkpoint calibration does not match the S1 MNIST training split and tree order"
    }
    $Invariant = [Globalization.CultureInfo]::InvariantCulture
    $Weights = @($Estimate.weights | ForEach-Object { ([double]$_).ToString("R", $Invariant) })
    if ($Weights.Count -ne 3) { throw "Expected three gate weights" }
    Write-Status "WEIGHTS row column morton: $($Weights -join ' ')"

    $Common = @("train.py", "--dataset", "mnist", "--front", "qconv4x3", "--front-readout", "linear",
                "--orders", "row", "column", "morton", "--side-level", "32", "--bond", "1",
                "--expert-head", "samebasis", "--dropout", "0", "--router", "none", "--mix", "logits",
                "--balance-weight", "0", "--entropy-weight", "0", "--gate-noise", "0",
                "--aug-degrees", "5", "--aug-translate", "0.05", "--aug-interpolation", "bilinear",
                "--batch-size", "64", "--epochs", "50", "--lr", "1e-3", "--weight-decay", "0",
                "--patience", "10", "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6",
                "--seed", "1", "--split-seed", "20260911", "--device", "cuda:0", "--num-workers", "0",
                "--data-root", ('"' + $DataRoot + '"'))
    $Failed = @()
    foreach ($Name in @("uniform", "fixed")) {
        $Out = Join-Path $Attempt $Name
        $ArgsForRun = $Common + @("--out-dir", ('"' + $Out + '"'))
        if ($Name -eq "fixed") { $ArgsForRun += @("--fixed-gate-weights") + $Weights }
        $Exit = Invoke-Step $Name $ArgsForRun
        if ($Exit -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $Out "summary.json"))) { $Failed += $Name }
    }
    if ($Failed.Count) { throw "Incomplete variants: $($Failed -join ', ')" }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
}
