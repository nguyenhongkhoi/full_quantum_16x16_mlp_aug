# Train three CNN controls sequentially on the same MNIST split.
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$DataRoot
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root
$Runs = (New-Item -ItemType Directory -Path (Join-Path $Root "runs") -Force).FullName
$Run = Join-Path $Runs ("cnn_dropout_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
New-Item -ItemType Directory -Path $Run | Out-Null
$Status = Join-Path $Run "status.txt"
$Report = Join-Path $Run "comparison.csv"
$env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $Run "_tmp")).FullName
$env:TMP = $env:TEMP
$env:TORCH_HOME = Join-Path $Run "_torch_cache"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" -Encoding ASCII
}

try {
    Write-Status "START launcher PID=$PID"
    (Get-Process -Id $PID).PriorityClass = "BelowNormal"
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $Common = @("classical_cnn\run_cnn.py", "--dataset", "mnist", "--arch", "small", "--lr", "3e-3",
                "--weight-decay", "0", "--aug-degrees", "5", "--aug-translate", "0.05",
                "--aug-interpolation", "bilinear", "--batch-size", "64", "--epochs", "50",
                "--patience", "10", "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6",
                "--seed", "1", "--split-seed", "20260911", "--device", "cuda:0", "--num-workers", "0",
                "--data-root", ('"' + $DataRoot + '"'))
    $Variants = @(
        @{ Name = "cnn_4_9_dro0"; Widths = @("4", "9"); Dropout = "0"; Params = 1804 },
        @{ Name = "cnn_4_9_dro05"; Widths = @("4", "9"); Dropout = "0.5"; Params = 1804 },
        @{ Name = "cnn_14_20_dro05"; Widths = @("14", "20"); Dropout = "0.5"; Params = 9378 }
    )
    $Failed = @()
    $Rows = [Collections.Generic.List[object]]::new()
    foreach ($Variant in $Variants) {
        $Name = $Variant.Name
        $Out = Join-Path $Run $Name
        $Arguments = $Common + @("--widths") + $Variant.Widths +
            @("--dropout", $Variant.Dropout, "--out-dir", ('"' + $Out + '"'))
        $Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Run "$Name.out.txt") `
            -RedirectStandardError (Join-Path $Run "$Name.err.txt") -PassThru
        $null = $Process.Handle
        Write-Status "RUN $Name PID=$($Process.Id)"
        $Process.WaitForExit()
        Write-Status "EXIT $Name code=$($Process.ExitCode)"
        $File = Join-Path $Out "summary.json"
        if ($Process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $File -PathType Leaf)) {
            $Failed += $Name
            continue
        }
        $Summary = Get-Content -LiteralPath $File -Raw | ConvertFrom-Json
        if ($Summary.param_counts.total -ne $Variant.Params) {
            $Failed += $Name
            Write-Status "FAIL $Name unexpected parameter count: $($Summary.param_counts.total)"
            continue
        }
        $Rows.Add([pscustomobject][ordered]@{
            variant = $Name
            parameters = $Variant.Params
            dropout = $Variant.Dropout
            max_val_pct = [math]::Round(100 * $Summary.best_val_acc, 4)
            ck_val_pct = [math]::Round(100 * $Summary.ck_val_acc, 4)
            max_epoch = $Summary.best_acc_epoch
            ck_epoch = $Summary.best_loss_epoch
            epochs = $Summary.total_epochs
        })
        $Rows | Export-Csv -LiteralPath $Report -NoTypeInformation -Encoding UTF8
    }
    if ($Failed.Count) { throw "Incomplete variants: $($Failed -join ', ')" }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
}
