# Train or smoke-test a shared tree and readout.
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [switch]$Smoke,
    [ValidateSet("none", "gelu", "h4")][string]$Activation = "none",
    [ValidateSet("nocorr-lowrank", "samebasis-lowrank", "tensor-f", "tensor-fusion", "tensor-residual")][string]$Head = "nocorr-lowrank",
    [ValidateRange(1, 204)][int]$Rank = 8,
    [ValidateRange(1, 204)][int]$Hidden = 16
)

$ErrorActionPreference = "Stop"
if ($Activation -eq "h4" -and ($Head -ne "tensor-fusion" -or $Rank -ne 20 -or $Hidden -ne 20)) {
    throw "H4 requires -Head tensor-fusion -Rank 20 -Hidden 20"
}
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root
$Runs = (New-Item -ItemType Directory -Path (Join-Path $Root "runs") -Force).FullName
$Mode = if ($Smoke) { "smoke" } else { "full" }
$Prefix = if ($Activation -eq "none") { "shared_tree" } else { "shared_tree_$Activation" }
$Width = if ($Head -eq "samebasis-lowrank") { 204 } else { 120 }
$ExpectedHead = ($Width + 10) * $Rank + 10
if ($Head -eq "tensor-f") {
    if ($Activation -ne "gelu") { throw "F requires -Activation gelu" }
    # Per unit: 40 spatial weights, 3 axes and 3 independent 10-class readouts.
    $ExpectedHead = (40 + 3 + 3 * 10) * $Rank + 10
}
$IsFusion = $Head -in "tensor-fusion", "tensor-residual"
if ($IsFusion) {
    if ($Activation -eq "none") { throw "Tensor fusion requires gelu or h4" }
    $ExpectedHead = 43 * $Rank + (3 * $Rank + 1 + 10) * $Hidden + 10
    if ($Head -eq "tensor-residual") { $ExpectedHead += 30 * $Rank }
}
$ExpectedTotal = 740 + $ExpectedHead
if ($Head -like "tensor-*" -or $Rank -ne 8 -or $Width -ne 120) { $Prefix += "_${Head}_r$Rank" }
if ($IsFusion) { $Prefix += "_h$Hidden" }
$Run = Join-Path $Runs ("${Prefix}_${Mode}_" + (Get-Date -Format "yyyyMMdd_HHmmss_fff"))
New-Item -ItemType Directory -Path $Run | Out-Null
$Status = Join-Path $Run "status.txt"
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
    Write-Output "RUN_DIR $Run"
    Write-Status "START launcher PID=$PID mode=$Mode activation=$Activation head=$Head rank=$Rank"
    (Get-Process -Id $PID).PriorityClass = "BelowNormal"
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $Arguments = @("train.py", "--dataset", "mnist", "--front", "qconv4x3", "--front-readout", "linear",
                   "--orders", "row", "column", "morton", "--side-level", "32", "--bond", "1",
                   "--share-tree", "--share-gates", "--expert-head", $Head,
                   "--head-rank", "$Rank", "--head-activation", $Activation, "--dropout", "0", "--router", "none", "--mix", "logits",
                   "--balance-weight", "0", "--entropy-weight", "0", "--gate-noise", "0",
                   "--aug-degrees", "5", "--aug-translate", "0.05", "--aug-interpolation", "bilinear",
                   "--batch-size", "64", "--lr", "1e-3", "--weight-decay", "0", "--patience", "10",
                   "--lr-factor", "0.5", "--lr-patience", "3", "--min-lr", "1e-6", "--seed", "1",
                   "--split-seed", "20260911", "--device", "cuda:0", "--num-workers", "0",
                   "--data-root", ('"' + $DataRoot + '"'), "--out-dir", ('"' + $Run + '"'))
    if ($Head -like "tensor-*") {
        $Arguments += @("--micro-batch-size", "32")
        if ($IsFusion) { $Arguments += @("--hidden", "$Hidden") }
    } else {
        $Arguments += "--share-head"
    }
    if ($Smoke) {
        $Arguments += @("--epochs", "2", "--limit-samples", "256")
    } else {
        $Arguments += @("--epochs", "50")
    }
    $Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Run "train.out.txt") `
        -RedirectStandardError (Join-Path $Run "train.err.txt") -PassThru
    $null = $Process.Handle
    Write-Status "RUN train PID=$($Process.Id)"
    $Process.WaitForExit()
    Write-Status "EXIT train code=$($Process.ExitCode)"
    if ($Process.ExitCode -ne 0) { throw "Training failed" }
    $Summary = Get-Content -LiteralPath (Join-Path $Run "summary.json") -Raw | ConvertFrom-Json
    if ($Summary.param_counts.total_free -ne $ExpectedTotal -or $Summary.param_counts.head -ne $ExpectedHead -or
        $Summary.param_counts.quantum_free -ne 248 -or $Summary.param_counts.front -ne 492 -or
        $Summary.param_counts.router -ne 0) { throw "Unexpected parameter counts" }
    if ($Smoke) {
        if ($Summary.total_epochs -ne 2) { throw "Incomplete smoke test" }
        $Checkpoint = Join-Path $Run "model_best_val_acc.pt"
        $Verify = @'
import sys
import torch
from qcnn import build_model

state = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = build_model(state["config"]["args"]).eval()
model.load_state_dict(state["model_state_dict"])
assert model.cores[0] is model.cores[1] is model.cores[2]
assert model.router is None
assert model.count_parameters()["total_free"] == int(sys.argv[3])
assert state["config"]["args"]["head_activation"] == sys.argv[2]
if model.expert_head == "tensor-f":
    first, second, third = model.projections
    assert first.projection is second.projection is third.projection
    assert len({id(branch.classifier) for branch in model.projections}) == 3
    features = torch.randn(2, 372)
    values = torch.cat((features[:, :24].reshape(2, 3, 8), features[:, 276:].reshape(2, 3, 32)), 2)
    proj = first.projection
    hidden = torch.nn.functional.gelu(torch.einsum("baq,ka,kq->bk", values, proj.axes, proj.spatial))
    expected = sum(branch.classifier(hidden) for branch in model.projections) + proj.output_bias
    torch.testing.assert_close(torch.stack([branch(features) for branch in model.projections]).mean(0), expected)
elif model.fusion is not None:
    assert model.projections[0] is model.projections[1] is model.projections[2]
    assert model.fusion.mlp[0].in_features == 3 * state["config"]["args"]["head_rank"]
    assert model.fusion.mlp[0].out_features == state["config"]["args"]["hidden"]
    assert (model.fusion.skip is not None) == (model.expert_head == "tensor-residual")
    if sys.argv[2] == "h4":
        proj = model.projections[0]
        features = torch.randn(2, 372)
        values = torch.cat((features[:, :24].reshape(2, 3, 8), features[:, 276:].reshape(2, 3, 32)), 2)
        z = torch.einsum("baq,ka,kq->bk", values, proj.axes, proj.spatial)
        expected = torch.cat((torch.nn.functional.gelu(z[:, :8]), z[:, 8:14].tanh(), z[:, 14:] ** 2), 1)
        torch.testing.assert_close(proj(features), expected)
        assert isinstance(model.fusion.mlp[1], torch.nn.GELU)
else:
    assert model.projections[0] is model.projections[1] is model.projections[2]
    head = model.projections[0].linear
    if sys.argv[2] == "gelu":
        assert len(head) == 3 and isinstance(head[1], torch.nn.GELU)
    else:
        assert len(head) == 2
with torch.inference_mode():
    logits = model(torch.zeros(1, 1, 28, 28))
    assert logits.shape == (1, 10)
    if model.fusion is None:
        torch.testing.assert_close(logits, model.last["expert_logits"].mean(dim=1))
    else:
        assert model.last["expert_logits"] is None and torch.isfinite(logits).all()
print("Checkpoint reload, shared modules and output verified")
'@
        $Verify | & $Python - $Checkpoint $Activation $ExpectedTotal
        if ($LASTEXITCODE -ne 0) { throw "Checkpoint verification failed" }
        Write-Status "SMOKE PASS: $ExpectedTotal FREE; checkpoint reload and output verified"
    }
    Write-Status "ALL_DONE"
} catch {
    Write-Status "STOP $($_.Exception.Message)"
    throw
}
