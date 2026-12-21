param(
    [Parameter(Mandatory=$true)][ValidateSet(3000)][int]$Count,
    [Parameter(Mandatory=$true)][int]$AllowedGpuPid,
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Source
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$run = Join-Path $root "s1_contrib_$Count"
$data = Join-Path $root 'qcnn_s1\mnist_data'
if (!(Test-Path "$data\FashionMNIST\raw") -or !(Test-Path $Python) -or !(Test-Path "$Source\main.py")) { throw 'Missing dependency' }
if (Test-Path $run) { throw 'Output already exists' }
New-Item -ItemType Directory -Path $run | Out-Null
Set-Location $run
try {
    (Get-Process -Id $PID).PriorityClass = 'BelowNormal'
    Set-Content train.pid $PID -Encoding Ascii
    New-Item -ItemType Directory -Path _tmp | Out-Null
    $env:TEMP = "$run\_tmp"
    $env:TMP = $env:TEMP
    $env:TORCH_HOME = $env:TEMP
    $env:PYTHONUTF8 = '1'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:FASHION_ROOT = $data
    $env:FASHION_RUN = "s1_contrib_$Count"
    $env:S1_TRACE = "15000"
    $env:S1_CONTRIB = "4"
    robocopy $Source "$run\mammoth" /E /XJ /XD .git checkpoints logs data __pycache__ .venv venv /XF *.pt *.pyd *.log /R:1 /W:1 > copy.log
    if ($LASTEXITCODE -ge 8) { throw 'Mammoth copy failed' }
    robocopy "$PSScriptRoot\mammoth_files" "$run\mammoth" /E /IS /IT /R:1 /W:1 > overlay.log
    if ($LASTEXITCODE -ge 8) { throw 'Overlay failed' }
    $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits -i 0
    $gpu | Set-Content gpu.log
    if ($LASTEXITCODE -ne 0 -or !$gpu -or [int]($gpu.Split(',')[1]) -lt 9500) { throw 'GPU unavailable' }
    $apps = @(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 0)
    if ($LASTEXITCODE -ne 0 -or ($apps | Where-Object { [int]$_ -ne $AllowedGpuPid })) { throw 'Unexpected GPU process' }
    $opts = "-u run_mammoth.py --name $env:FASHION_RUN --end_at 4 --dataset rot-fashion --backbone qcnn-s1 --model er-project --projection_strength 0.0 --optimizer adam --lr 1e-3 --batch_size 32 --n_epochs 1 --seed 0 --device cuda:0 --validation 10 --validation_mode complete --enable_other_metrics 1 --num_workers 0 --buffer_size 5120 --minibatch_size 32"
    $child = Start-Process -FilePath $Python -ArgumentList $opts -WorkingDirectory "$run\mammoth" -RedirectStandardOutput "$run\train.log" -RedirectStandardError "$run\train.err" -WindowStyle Hidden -PassThru
    Set-Content python.pid $child.Id -Encoding Ascii
    $handle = $child.Handle
    $child.PriorityClass = 'BelowNormal'
    $child.WaitForExit()
    Set-Content train.exit $child.ExitCode -Encoding Ascii
} catch {
    $_.Exception.Message | Set-Content launcher.err
    Set-Content train.exit 125 -Encoding Ascii
    exit 125
}
