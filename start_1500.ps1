param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][ValidateSet('cifar','fashion')][string]$Dataset,
    [Parameter(Mandatory=$true)][string]$Old,
    [string]$New,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [string]$Wsc,
    [Parameter(Mandatory=$true)][string]$Run,
    [int]$Epochs = 70,
    [int]$Tasks = 10,
    [string]$Lr = '0.1'
)
# Run again with the same -Run to resume at the first unfinished task.
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path "$Run\_tmp" | Out-Null
Set-Location $Run
try {
    Set-Content launcher.pid $PID -Encoding Ascii
    Remove-Item train.exit,launcher.err -ErrorAction SilentlyContinue
    $env:TEMP = "$Run\_tmp"
    $env:TMP = $env:TEMP
    $env:PYTHONUTF8 = '1'
    $env:OMP_NUM_THREADS = '4'
    $env:MKL_NUM_THREADS = '4'
    $env:CUDA_VISIBLE_DEVICES = '0'
    $apps = @(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
    if ($LASTEXITCODE -ne 0 -or $apps.Count) {throw 'GPU busy'}
    $need = @($Python,$Checkpoint)
    if ($Dataset -eq 'cifar') {$need += "$Old\cifar-10-batches-py","$New\cifar-100-python","$Wsc\exps"} else {$need += "$Old\FashionMNIST\raw"}
    foreach ($p in $need) {if (!(Test-Path $p)) {throw "Missing $p"}}
    $script = Join-Path $PSScriptRoot 'mammoth_files\s1_1500.py'
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $opts = "-u ""$script"" --dataset $Dataset --old ""$Old"" --checkpoint ""$Checkpoint"" --seed 0 --lr $Lr --epochs $Epochs --tasks $Tasks"
    if ($Dataset -eq 'cifar') {$opts += " --new ""$New"" --wsc ""$Wsc"""}
    $child = Start-Process -FilePath $Python -ArgumentList $opts -WorkingDirectory $Run -RedirectStandardOutput "$Run\train_$stamp.log" -RedirectStandardError "$Run\train_$stamp.err" -WindowStyle Hidden -PassThru
    $handle = $child.Handle
    Set-Content train.pid $child.Id -Encoding Ascii
    Set-Content status.txt "TRAIN $stamp"
    $child.WaitForExit()
    Set-Content train.exit $child.ExitCode -Encoding Ascii
    if ($child.ExitCode -ne 0 -or !(Select-String -Quiet -Path "train_$stamp.log" -Pattern '^ALL_DONE$')) {throw 'Training failed'}
    Set-Content status.txt 'DONE'
} catch {
    $_.Exception.Message | Set-Content launcher.err
    Set-Content status.txt 'ERROR'
    exit 1
}
