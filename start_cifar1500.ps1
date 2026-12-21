param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Old,
    [Parameter(Mandatory=$true)][string]$New,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$Wsc,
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
    foreach ($p in $Python,$Checkpoint,"$Old\cifar-10-batches-py","$New\cifar-100-python","$Wsc\exps") {if (!(Test-Path $p)) {throw "Missing $p"}}
    $script = Join-Path $PSScriptRoot 'mammoth_files\cifar1500.py'
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $opts = "-u ""$script"" --old ""$Old"" --new ""$New"" --checkpoint ""$Checkpoint"" --wsc ""$Wsc"" --seed 0 --lr $Lr --epochs $Epochs --tasks $Tasks"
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
