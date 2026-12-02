# Run the size-matched CNN and S1 sequentially on CUDA, with 20 Rotated MNIST tasks each.
param([string]$BasePython)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Mammoth = Join-Path $Root "mammoth"
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Attempt = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$LogDir = Join-Path $Root "logs"
$Status = Join-Path $LogDir "s1_er_$Attempt.status.txt"

function Write-Status([string]$Message) {
    $Line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Add-Content -LiteralPath $Status -Value $Line -Encoding ascii
    Write-Host $Line
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
foreach ($Folder in @("_tmp", "_pip_cache", "_torch_cache")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Root $Folder) | Out-Null
}
$env:TEMP = Join-Path $Root "_tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $Root "_pip_cache"
$env:TORCH_HOME = Join-Path $Root "_torch_cache"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"

Start-Transcript -Path (Join-Path $LogDir "s1_er_$Attempt.launcher.txt") | Out-Null
try {
    Write-Status "START launcher PID=$PID"
    $SetupOptions = @("-SkipTest", "-NoSystemInstall")
    if ($BasePython) { $SetupOptions += @("-BasePython", $BasePython) }
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "setup.ps1") @SetupOptions
    if ($LASTEXITCODE -ne 0) { throw "Setup exited with code $LASTEXITCODE" }

    Push-Location $Mammoth
    try {
        $Probe = @'
from argparse import Namespace
import torch
from backbone import get_backbone
from datasets.rot_mnist import RotatedMNIST
from models import get_model_class

assert torch.cuda.is_available(), "CUDA required"
assert RotatedMNIST.N_TASKS == 20
assert get_model_class(Namespace(model="er-s1")).NAME == "er-s1"
s1 = get_backbone(Namespace(backbone="qcnn-s1", num_classes=10))
cnn = get_backbone(Namespace(backbone="cnn-14-20", num_classes=10))
counts = s1.model.count_parameters()
assert counts["total_free"] == 9389
assert counts["total_free_nophase"] == 9135
assert sum(p.numel() for p in cnn.parameters()) == 9378
x = torch.ones((8, 8), device="cuda:0")
assert (x @ x)[0, 0].item() == 8
print(torch.cuda.get_device_name(0), "S1 FREE=9389 (no phase=9135), CNN=9378, tasks=20")
'@
        $Probe | & $Python -
        if ($LASTEXITCODE -ne 0) { throw "CUDA or configuration check exited with code $LASTEXITCODE" }
        Write-Status "READY CUDA; S1 FREE=9389 (no phase=9135); CNN=9378; tasks=20"

        $Common = @("--dataset", "rot-mnist", "--model", "er-s1", "--optimizer", "adam", "--lr", "1e-3",
                    "--batch_size", "32", "--n_epochs", "1", "--seed", "0", "--device", "cuda:0",
                    "--validation", "10", "--validation_mode", "complete", "--enable_other_metrics", "1",
                    "--num_workers", "0", "--buffer_size", "5120", "--minibatch_size", "32")
        $Failed = @()
        foreach ($Backbone in @("cnn-14-20", "qcnn-s1")) {
            $Name = ($Backbone -replace "-", "") + "_er_buf5120_seed0_" + $Attempt
            $RunLog = Join-Path "logs" "log_$Name.txt"
            Write-Status "RUN $Backbone log=mammoth\$RunLog"
            & $Python run_mammoth.py --name $Name --backbone $Backbone @Common
            $RunExit = $LASTEXITCODE
            if ($RunExit -eq 0 -and (Test-Path -LiteralPath $RunLog) -and
                (Select-String -LiteralPath $RunLog -Pattern "Accuracy for 20 task" -Quiet) -and
                (Select-String -LiteralPath $RunLog -Pattern "Accuracy for final task" -Quiet)) {
                Write-Status "DONE $Backbone"
            } else {
                Write-Status "FAILED $Backbone exit=$RunExit"
                $Failed += $Backbone
            }
            & $Python export_mammoth_logs.py
            if ($LASTEXITCODE -ne 0) { throw "CSV export exited with code $LASTEXITCODE" }
        }
        if ($Failed.Count) { throw "Incomplete runs: $($Failed -join ', ')" }
    } finally {
        Pop-Location
    }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
} finally {
    Stop-Transcript | Out-Null
}
