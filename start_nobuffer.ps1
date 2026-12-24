param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Data,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$Run,
    [int]$Epochs = 70,
    [int]$Patience = 7,
    [int]$Tasks = 20,
    [string]$Lr = '0.01',
    [ValidateSet('s1','cnn')][string]$Model = 's1',
    [switch]$ShareGpu,
    [switch]$EvalSeen,
    [string]$Only = '',
    [string]$Source = ''
)
# S1, 20 rotated Fashion tasks, 1500 new images, no replay. Same -Run resumes at the first unfinished task.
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
    if ($LASTEXITCODE -ne 0 -or ($apps.Count -and !$ShareGpu)) {throw 'GPU busy'}
    $need = @($Python,$Checkpoint)
    $need += "$Data\FashionMNIST\raw"
    foreach ($p in $need) {if (!(Test-Path $p)) {throw "Missing $p"}}
    $script = Join-Path $PSScriptRoot 'mammoth_files\s1_nobuffer.py'
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $opts = "-u ""$script"" --model $Model --data ""$Data"" --checkpoint ""$Checkpoint"" --seed 0 --lr $Lr --epochs $Epochs --patience $Patience --tasks $Tasks"
    if ($EvalSeen) {$opts += " --eval-seen"}
    if ($Only) {$opts += " --only $Only --source ""$Source"""}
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
