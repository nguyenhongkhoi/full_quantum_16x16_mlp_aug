param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Wsc,
    [Parameter(Mandatory=$true)][string]$Run,
    [Parameter(Mandatory=$true)][string]$TaskOne
)
$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'mammoth_files\transfer.py'
if ((Test-Path $Run) -or !(Test-Path $Python) -or !(Test-Path "$Wsc\utils\data_manager.py")) {throw 'Check output and prerequisites'}
New-Item -ItemType Directory -Path $Run | Out-Null
Set-Location $Run
try {
    (Get-Process -Id $PID).PriorityClass = 'BelowNormal'
    Set-Content launcher.pid $PID -Encoding Ascii
    New-Item -ItemType Directory -Path _tmp,data | Out-Null
    $env:TEMP = "$Run\_tmp"
    $env:TMP = $env:TEMP
    $env:TORCH_HOME = $env:TEMP
    $env:PYTHONUTF8 = '1'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $prepare = Join-Path $PSScriptRoot 'mammoth_files\prepare_transfer.py'
    $shared = Join-Path (Split-Path $Run) 's1_transfer_48\data'
    $checkpoint = Join-Path $TaskOne 'runs\cifar10_S1_samebasis\model_best_val_loss.pt'
    if (!(Test-Path $checkpoint)) {throw 'Missing checkpoint'}
    function Invoke-CifarPhase([string]$Phase, [string]$Options) {
        $child = Start-Process -FilePath $Python -ArgumentList $Options -WorkingDirectory $Run -RedirectStandardOutput "$Run\$Phase.log" -RedirectStandardError "$Run\$Phase.err" -WindowStyle Hidden -PassThru
        Set-Content "$Phase.pid" $child.Id -Encoding Ascii
        $handle = $child.Handle
        $child.PriorityClass = 'BelowNormal'
        $child.WaitForExit()
        $code = $child.ExitCode
        if ($null -eq $code) {throw "Missing exit status $Phase"}
        Set-Content "$Phase.exit" $code -Encoding Ascii
        if ($code -ne 0) {throw "$Phase failed with exit $code"}
    }
    Set-Content status.txt 'PREPARE'
    $env:CUDA_VISIBLE_DEVICES = '-1'
    Invoke-CifarPhase 'prepare' "-u ""$prepare"" ""$shared"""
    if (!(Select-String -Quiet -Path prepare.log -Pattern '^PREPARED$')) {throw 'Invalid split'}
    Set-Content status.txt 'WAIT_GPU'
    $source = Get-Content source.txt
    $opts = "-u ""$script"" --old ""$TaskOne\mnist_data"" --new ""$source"" --checkpoint ""$checkpoint"" --wsc ""$Wsc"" --seed 0 --lr 0.001 --batch-size 32 --epochs 20"
    $quiet = 0
    $deadline = (Get-Date).AddDays(3)
    while ($quiet -lt 2) {
        if ((Get-Date) -gt $deadline) {throw 'GPU wait expired'}
        $gpu = nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or !$gpu) {throw 'GPU check failed'}
        $apps = @(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
        if ($LASTEXITCODE -ne 0) {throw 'Process check failed'}
        $unknown = @($apps | Where-Object { $_.Trim() -ne '5328' })
        $known = ($apps.Count -eq 1 -and !$unknown.Count -and (Get-Process -Id 12756 -ErrorAction SilentlyContinue))
        if (($known -and [int]($gpu.Split(',')[1]) -ge 10500) -or (!$apps.Count -and [int]($gpu.Split(',')[0]) -le 5 -and [int]($gpu.Split(',')[1]) -ge 18000)) {
            $quiet++
        } else {
            $quiet = 0
        }
        Add-Content gpu.log "$(Get-Date -Format s) $gpu apps=$($apps.Count) idle_checks=$quiet"
        if ($quiet -lt 2) {if ($quiet) {Start-Sleep -Seconds 3} else {Start-Sleep -Seconds 120}}
    }
    $env:CUDA_VISIBLE_DEVICES = '0'
    Set-Content status.txt 'TRAIN'
    Invoke-CifarPhase 'train' $opts
    if (!(Select-String -Quiet -Path train.log -Pattern '^ALL_DONE$')) {throw 'Incomplete training'}
    foreach ($t in 2..11) {
        $dir = 'logs\task_{0:D2}' -f $t
        if ((Import-Csv "$dir\trend.csv").Count -ne 60 -or (Import-Csv "$dir\loss.csv").Count -ne 380 -or !(Test-Path "$dir\selection.csv")) {throw 'Missing output'}
    }
    Set-Content status.txt 'DONE'
    Set-Content launcher.exit 0 -Encoding Ascii
} catch {
    $_.Exception.Message | Set-Content launcher.err
    Set-Content status.txt 'ERROR'
    Set-Content launcher.exit 1 -Encoding Ascii
    exit 1
}
