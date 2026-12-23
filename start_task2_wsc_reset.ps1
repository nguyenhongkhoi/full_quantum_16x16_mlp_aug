param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Data,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Run,
    [string]$Arms = 'A,B,E,N0',
    [switch]$Resume
)
# WSC step 1 on S1 Fashion task 2 (seed 0): self test of the reset, then arms A, B, E (branch at epoch 16) and N0.
# -Resume reuses an existing run folder: finished arms and the saved epoch-16 state are kept.
$ErrorActionPreference = 'Stop'
if ((Test-Path -LiteralPath $Run) -and !$Resume) {throw 'Output already exists (use -Resume to continue it)'}
foreach ($path in $Python,"$Data\FashionMNIST\raw",$Checkpoint,"$Source\logs\task_02\trace.npz","$Source\logs\split.csv") {
    if (!(Test-Path -LiteralPath $path)) {throw "Missing input $path"}
}
$gpu = nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0 -or !$gpu) {throw 'GPU query failed'}
$apps = @(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if ($LASTEXITCODE -ne 0) {throw 'GPU process query failed'}
$util,$free = $gpu.Split(',') | ForEach-Object {[int]$_.Trim()}
if ($apps.Count -or $util -gt 5 -or $free -lt 18000) {throw "GPU busy ($gpu)"}
New-Item -ItemType Directory -Force -Path "$Run\_tmp" | Out-Null
Set-Location -LiteralPath $Run
try {
    Set-Content launcher.pid $PID -Encoding Ascii
    $env:TEMP = "$Run\_tmp"
    $env:TMP = $env:TEMP
    $env:TORCH_HOME = $env:TEMP
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:OMP_NUM_THREADS = '4'
    $env:MKL_NUM_THREADS = '4'
    $env:CUDA_VISIBLE_DEVICES = '0'
    $script = Join-Path $PSScriptRoot 'mammoth_files\task2_wsc_reset.py'
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'

    Set-Content status.txt SELFTEST -Encoding Ascii
    $opts = "-u ""$script"" --selftest --checkpoint ""$Checkpoint"" --seed 0"
    $child = Start-Process -FilePath $Python -ArgumentList $opts -WorkingDirectory $Run -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Run\selftest_$stamp.log" -RedirectStandardError "$Run\selftest_$stamp.err"
    $handle = $child.Handle
    $child.WaitForExit()
    if ($child.ExitCode -ne 0 -or !(Select-String -Quiet -Path "selftest_$stamp.log" -Pattern '^SELFTEST_PASS$')) {throw 'Self test failed'}

    $opts = "-u ""$script"" --old ""$Data"" --checkpoint ""$Checkpoint"" --source ""$Source"" --seed 0 --lr 0.01 --epochs 70 --reset-epoch 16 --alpha 0.5 --keep 0.2 --every 5 --big-per-class 200 --arms $Arms"
    $child = Start-Process -FilePath $Python -ArgumentList $opts -WorkingDirectory $Run -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Run\train_$stamp.log" -RedirectStandardError "$Run\train_$stamp.err"
    $handle = $child.Handle
    Set-Content train.pid $child.Id -Encoding Ascii
    Set-Content status.txt TRAIN -Encoding Ascii
    $child.WaitForExit()
    Set-Content train.exit $child.ExitCode -Encoding Ascii
    if ($child.ExitCode -ne 0 -or !(Select-String -Quiet -Path "train_$stamp.log" -Pattern '^ALL_DONE$')) {throw 'Experiment failed'}
    Set-Content status.txt DONE -Encoding Ascii
} catch {
    $_.Exception.Message | Set-Content launcher.err
    Set-Content status.txt ERROR -Encoding Ascii
    exit 1
}
