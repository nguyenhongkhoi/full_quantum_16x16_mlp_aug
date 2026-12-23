param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Data,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Run,
    [int]$Epochs = 20
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Run) {throw 'Output already exists'}
foreach ($path in $Python,"$Data\FashionMNIST\raw",$Checkpoint,"$Source\logs\task_02\trace.npz") {
    if (!(Test-Path -LiteralPath $path)) {throw "Missing input $path"}
}
$gpu = nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0 -or !$gpu) {throw 'GPU query failed'}
$apps = @(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if ($LASTEXITCODE -ne 0) {throw 'GPU process query failed'}
$util,$free = $gpu.Split(',') | ForEach-Object {[int]$_.Trim()}
if ($apps.Count -or $util -gt 5 -or $free -lt 18000) {throw "GPU busy ($gpu)"}
New-Item -ItemType Directory -Path "$Run\_tmp" | Out-Null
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
    $script = Join-Path $PSScriptRoot 'mammoth_files\task2_top20.py'
    $opts = "-u ""$script"" --old ""$Data"" --checkpoint ""$Checkpoint"" --source ""$Source"" --seed 0 --lr 0.01 --epochs $Epochs"
    $child = Start-Process -FilePath $Python -ArgumentList $opts -WorkingDirectory $Run -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Run\train.log" -RedirectStandardError "$Run\train.err"
    $handle = $child.Handle
    Set-Content train.pid $child.Id -Encoding Ascii
    Set-Content status.txt TRAIN -Encoding Ascii
    $child.WaitForExit()
    Set-Content train.exit $child.ExitCode -Encoding Ascii
    if ($child.ExitCode -ne 0 -or !(Select-String -Quiet -Path train.log -Pattern '^ALL_DONE$')) {throw 'Experiment failed'}
    Set-Content status.txt DONE -Encoding Ascii
} catch {
    $_.Exception.Message | Set-Content launcher.err
    Set-Content status.txt ERROR -Encoding Ascii
    exit 1
}
