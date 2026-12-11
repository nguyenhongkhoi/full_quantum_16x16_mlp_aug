# Run two backbones sequentially on CUDA, with 20 Rotated MNIST tasks each.
# Use -CnnDropout in an existing Mammoth installation to run both dropout controls.
# Pass -PreparedMammothRoot to copy a prepared installation into a fresh checkout and reuse its venv.
param([string]$BasePython, [switch]$CnnDropout, [string]$PreparedMammothRoot)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Mammoth = Join-Path $Root "mammoth"
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Attempt = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$LogDir = Join-Path $Root "logs"
$LogPrefix = "s1_er"
$Backbones = @("cnn-14-20", "qcnn-s1")
if ($CnnDropout) {
    $LogPrefix = "cnn_dropout04"
    $Backbones = @("cnn-14-20-dropout04", "cnn-85k-dropout04")
}
$Status = Join-Path $LogDir "${LogPrefix}_$Attempt.status.txt"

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

Start-Transcript -Path (Join-Path $LogDir "${LogPrefix}_$Attempt.launcher.txt") | Out-Null
try {
    Write-Status "START launcher PID=$PID"
    if ($CnnDropout) {
        (Get-Process -Id $PID).PriorityClass = "BelowNormal"
        if ($PreparedMammothRoot) {
            $PreparedMammoth = Join-Path $PreparedMammothRoot "mammoth"
            $Python = Join-Path $PreparedMammothRoot ".venv\Scripts\python.exe"
            if (-not (Test-Path -LiteralPath $Python -PathType Leaf) -or
                -not (Test-Path -LiteralPath (Join-Path $PreparedMammoth "main.py") -PathType Leaf) -or
                (Test-Path -LiteralPath $Mammoth)) {
                throw "Supply a prepared Mammoth installation and launch from a fresh checkout."
            }
            Write-Status "COPY prepared Mammoth into the run checkout"
            & robocopy.exe $PreparedMammoth $Mammoth /E /XJ /R:1 /W:1 /NP /NFL /NDL /XD logs checkpoints results __pycache__ /XF *.pt *.pth *.ckpt
            if ($LASTEXITCODE -ge 8) { throw "Mammoth copy failed with exit $LASTEXITCODE" }
            Copy-Item -LiteralPath (Join-Path $Root "mammoth_files\qcnn") -Destination $Mammoth -Recurse -Force
            Copy-Item -LiteralPath (Join-Path $Root "mammoth_files\models\er_s1.py") -Destination (Join-Path $Mammoth "models")
            foreach ($File in @("run_mammoth.py", "export_mammoth_logs.py")) {
                Copy-Item -LiteralPath (Join-Path $Root "mammoth_files\$File") -Destination $Mammoth
            }
        }
        if (-not (Test-Path -LiteralPath $Python -PathType Leaf) -or
            -not (Test-Path -LiteralPath (Join-Path $Mammoth "run_mammoth.py") -PathType Leaf)) {
            throw "The dropout runs require the existing Mammoth installation and .venv."
        }
        foreach ($File in @("QuantumCL.py", "QuantumS1.py")) {
            Copy-Item -LiteralPath (Join-Path $Root "mammoth_files\backbone\$File") -Destination (Join-Path $Mammoth "backbone")
        }
    } else {
        $SetupOptions = @("-SkipTest", "-NoSystemInstall")
        if ($BasePython) { $SetupOptions += @("-BasePython", $BasePython) }
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "setup.ps1") @SetupOptions
        if ($LASTEXITCODE -ne 0) { throw "Setup exited with code $LASTEXITCODE" }
    }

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
        $Ready = "READY CUDA; S1 FREE=9389 (no phase=9135); CNN=9378; tasks=20"
        if ($CnnDropout) {
            $Probe = @'
from argparse import Namespace
import torch
from backbone import get_backbone
from datasets.rot_mnist import RotatedMNIST

assert torch.cuda.is_available(), "CUDA required"
assert RotatedMNIST.N_TASKS == 20
for name, expected in (("cnn-14-20-dropout04", 9378), ("cnn-85k-dropout04", 85258)):
    cnn = get_backbone(Namespace(backbone=name, num_classes=10))
    assert sum(p.numel() for p in cnn.parameters()) == expected
    dropout = cnn.model.head[-2]
    assert isinstance(dropout, torch.nn.Dropout) and dropout.p == 0.4
'@
            $Ready = "READY CUDA; CNN=9378 and 85258; dropout=0.4; tasks=20"
        }
        $Probe | & $Python -
        if ($LASTEXITCODE -ne 0) { throw "CUDA or configuration check exited with code $LASTEXITCODE" }
        Write-Status $Ready

        $Common = @("--dataset", "rot-mnist", "--model", "er-s1", "--optimizer", "adam", "--lr", "1e-3",
                    "--batch_size", "32", "--n_epochs", "1", "--seed", "0", "--device", "cuda:0",
                    "--validation", "10", "--validation_mode", "complete", "--enable_other_metrics", "1",
                    "--num_workers", "0", "--buffer_size", "5120", "--minibatch_size", "32")
        $Failed = @()
        foreach ($Backbone in $Backbones) {
            $Name = ($Backbone -replace "-", "") + "_er_buf5120_seed0_" + $Attempt
            $RunLog = Join-Path "logs" "log_$Name.txt"
            Write-Status "RUN $Backbone log=mammoth\$RunLog"
            # Python sends warnings and progress to stderr. Its exit code decides whether it failed.
            $ErrorActionPreference = "Continue"
            try {
                & $Python run_mammoth.py --name $Name --backbone $Backbone @Common
                $RunExit = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = "Stop"
            }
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
