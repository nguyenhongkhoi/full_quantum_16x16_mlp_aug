# Run the routed and sequential shared-MLP fine-tunes concurrently.
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [int]$Epochs = 5,
    [int]$BatchSize = 64,
    [int]$Seed = 1
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Tag = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$Attempt = Join-Path $Root "runs\shared_mlp_$Tag"
$Status = Join-Path $Attempt "status.txt"
New-Item -ItemType Directory -Path $Attempt -Force | Out-Null
$env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $Attempt "_tmp") -Force).FullName
$env:TMP = $env:TEMP
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" -Encoding ASCII
}

try {
    Write-Status "START launcher PID=$PID"
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $common = @("train.py", "--dataset", "mnist", "--front", "qconv4x3", "--front-readout", "linear",
                "--orders", "row", "column", "morton", "--side-level", "32", "--bond", "1",
                "--expert-head", "shared-mlp", "--expert-hidden", "16", "--dropout", "0",
                "--mix", "logits", "--aug-degrees", "5", "--aug-translate", "0.05",
                "--aug-interpolation", "bilinear", "--batch-size", "$BatchSize", "--epochs", "$Epochs",
                "--lr", "3e-4", "--patience", "$Epochs", "--lr-factor", "0.5", "--lr-patience", "3",
                "--min-lr", "1e-6", "--weight-decay", "0", "--seed", "$Seed", "--split-seed", "20260911",
                "--device", "cuda:0", "--num-workers", "0", "--data-root", ('"' + $DataRoot + '"'),
                "--init-from-s1", ('"' + $Checkpoint + '"'))
    $variants = @(
        @{ Name = "routed"; Args = @("--router", "quantum", "--router-source", "encoder", "--router-grid", "4", "4",
                                   "--router-qubits", "8", "--router-layers", "1", "--router-ansatz", "se",
                                   "--router-init-scale", "0.01", "--gate-noise", "0", "--balance-weight", "0.01",
                                   "--entropy-weight", "0") },
        @{ Name = "sequential"; Args = @("--router", "none", "--tree-sequential", "--balance-weight", "0",
                                       "--entropy-weight", "0") }
    )
    foreach ($variant in $variants) {
        $name = $variant.Name
        $out = Join-Path $Attempt $name
        $options = @{
            FilePath = $Python
            ArgumentList = $common + $variant.Args + @("--out-dir", ('"' + $out + '"'))
            WorkingDirectory = $Root
            WindowStyle = "Hidden"
            PassThru = $true
            RedirectStandardOutput = Join-Path $Attempt "$name.out.txt"
            RedirectStandardError = Join-Path $Attempt "$name.err.txt"
        }
        $variant.Process = Start-Process @options
        $null = $variant.Process.Handle
        Write-Status "RUN $name PID=$($variant.Process.Id)"
    }
    $failed = @()
    while ($variants.Count -gt 0) {
        $running = @()
        foreach ($variant in $variants) {
            $process = $variant.Process
            if ($process.HasExited) {
                $out = Join-Path $Attempt $variant.Name
                Write-Status "EXIT $($variant.Name) code=$($process.ExitCode)"
                if ($process.ExitCode -ne 0 -or !(Test-Path -LiteralPath (Join-Path $out "summary.json"))) {
                    $failed += $variant.Name
                }
            } else {
                $running += $variant
            }
        }
        $variants = $running
        if ($variants.Count -gt 0) { Start-Sleep -Seconds 10 }
    }
    if ($failed.Count -gt 0) { throw "Incomplete variants: $($failed -join ', ')" }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
}
