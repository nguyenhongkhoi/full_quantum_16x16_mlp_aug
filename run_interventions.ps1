param(
 [Parameter(Mandatory)][ValidateSet("qcnn-s1","cnn-14-20")][string]$Backbone,
 [Parameter(Mandatory)][string]$Prepared,
 [Parameter(Mandatory)][string]$DataRoot,
 [switch]$CPU,
 [int]$ShareWithPid=0,
 [int]$AllocatorMiB=0
)
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$Root=$PSScriptRoot
$Status=Join-Path $Root "screen.log"
$Work=Join-Path $Root "mammoth"
$Python=Join-Path $Prepared ".venv\Scripts\python.exe"
$proc=Get-Process -Id $PID
$proc.PriorityClass="BelowNormal"
if($ShareWithPid){
 if($CPU -or $ShareWithPid -lt 1 -or $AllocatorMiB -lt 1){throw "Invalid shared GPU parameters"}
 $peer=Get-Process -Id $ShareWithPid -ErrorAction Stop
 $peerStart=$peer.StartTime
 $env:FASHION_ALLOCATOR_MIB="$AllocatorMiB"
}
if($CPU){
 $proc.ProcessorAffinity=[intptr]192
 $env:CUDA_VISIBLE_DEVICES="-1"
}
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS="2"
$env:TEMP=$env:TMP=(New-Item -ItemType Directory -Force "_tmp").FullName
$env:TORCH_HOME=Join-Path $Root "_torch"
$env:HF_HOME=Join-Path $Root "_hf"
$env:PYTHONUNBUFFERED="1"
$env:PYTHONIOENCODING="utf-8"
$env:FASHION_FAST="1"
$env:FASHION_ROOT=$DataRoot
function Write-EventLine([string]$Message){
 Add-Content -Encoding ascii -LiteralPath $Status -Value "$(Get-Date -Format s) $Message"
}
function Confirm-Device {
 if($CPU){return}
 if($ShareWithPid){
  for($attempt=0;$attempt -lt 30;$attempt++){
   $gpu=& nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
   if($LASTEXITCODE -ne 0 -or $gpu -notmatch '^(\d+),\s*(\d+)$'){throw "GPU query failed"}
   $util=[int]$Matches[1]
   $free=[int]$Matches[2]
   $apps=@(& nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
   if($LASTEXITCODE -ne 0){throw "GPU process query failed"}
   $ids=@($apps | Where-Object {$_ -match '\S'} | ForEach-Object {[int]$_})
   Write-EventLine "GPU $gpu compute=$ids allocatorMiB=$AllocatorMiB"
   if($free -ge ($AllocatorMiB+2048)){
    if(!$ids.Count -and $util -le 10){return}
    if($ids.Count -eq 1 -and $ids[0] -eq $ShareWithPid){
     $active=Get-Process -Id $ShareWithPid -ErrorAction SilentlyContinue
     if($active -and $active.StartTime -eq $peerStart){return}
    }
   }
   Write-EventLine "WAIT_GPU"
   Start-Sleep -Seconds 60
  }
  throw "GPU busy or insufficient headroom"
 }
 $gpu=& nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
 Write-EventLine "GPU $gpu"
 if($LASTEXITCODE -ne 0 -or $gpu -notmatch '^(\d+),\s*(\d+)$'){throw "GPU query failed"}
 if([int]$Matches[1] -gt 10 -or [int]$Matches[2] -lt 12000){throw "GPU busy"}
}
function Invoke-Case([int]$Seed,[string]$Variant,[int]$Tasks){
 $name="screen_$($Backbone)_$($Seed)_$($Variant)_t$Tasks"
 $pass=Join-Path $Root "$name.done"
 if(Test-Path $pass){return}
 $strength="0.0"
 $method=$Variant
 if($Variant -eq "half"){$strength="0.5";$method="standard"}
 if($Variant -eq "agem"){$strength="1.0"}
 $name+="_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
 $env:FASHION_RUN=$name
 $argv=@("-u","run_mammoth.py","--name",$name,"--end_at",$Tasks,"--dataset","rot-fashion",
  "--model","er-project","--backbone",$Backbone,"--variant",$method,"--projection_strength",$strength,
  "--optimizer","adam","--lr","0.001","--batch_size","32","--minibatch_size","32","--buffer_size","5120",
  "--seed",$Seed,"--n_epochs","1","--validation","10","--validation_mode","complete",
  "--enable_other_metrics","1","--num_workers","0","--retention","0.9","--candidates","64")
 if(!$CPU){$argv+=@("--device","cuda:0")}
 if($Tasks -eq 2){$argv+=@("--debug_mode","1")}
 Confirm-Device
 $p=Start-Process -WindowStyle Hidden -FilePath $Python -WorkingDirectory $Work -ArgumentList $argv -PassThru -RedirectStandardOutput "$Root\$name.out" -RedirectStandardError "$Root\$name.err"
 $null=$p.Handle
 $p.PriorityClass="BelowNormal"
 Write-EventLine "RUN PID=$($p.Id) $argv"
 $p.WaitForExit()
 $log=Join-Path $Work "logs\log_$name.txt"
 if($p.ExitCode -ne 0 -or !(Select-String -Path $log -Pattern "Accuracy for $Tasks task" -Quiet)){
  throw "failed $name exit=$($p.ExitCode)"
 }
 if($Tasks -eq 5 -and !(Select-String -Path $log -Pattern 'samples=5000' -Quiet)){throw "wrong train size"}
 if($Tasks -eq 5 -and !(Select-String -Path $log -Pattern 'samples=1000' -Quiet)){throw "wrong val size"}
 if($Tasks -eq 5 -and $method -in @("bzero","mir","adam_margin","adam_loss") -and !(Select-String -Path $log -Pattern 'attempts=[1-9]' -Quiet)){throw "inactive method"}
 Set-Content -LiteralPath $pass -Value $name -Encoding ascii
 Write-EventLine "DONE $name"
}
try{
 Write-EventLine "BEGIN $PID"
 if(!$CPU){
  $deadline=(Get-Date).AddHours(2)
  while(!(Test-Path "$Prepared\.setup_done")){
   if((Test-Path "$Prepared\setup18.exit") -or (Get-Date) -gt $deadline){throw "setup incomplete"}
   Write-EventLine "WAIT_SETUP"
   Start-Sleep -Seconds 60
  }
 }
 if(!(Test-Path "$Work\main.py")){
  & robocopy.exe "$Prepared\mammoth" $Work /E /XJ /R:1 /W:1 /NP /NFL /NDL /XD logs checkpoints results data __pycache__ .git /XF *.pt *.pth *.ckpt | Out-Null
  if($LASTEXITCODE -ge 8){throw "Mammoth copy failed"}
 }
 Copy-Item "$Root\mammoth_files\*" $Work -Recurse -Force
 Set-Location $Work
 Confirm-Device
 if(!$CPU){
  & $Python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__); x=torch.ones((2,2),device='cuda');assert (x@x)[0,0].item()==2"
  if($LASTEXITCODE){throw "CUDA test failed"}
 }
 foreach($method in "bzero","adam_margin"){Invoke-Case 0 $method 2}
 Write-EventLine "SMOKE_PASS"
 foreach($seed in 0,1,2){
  foreach($method in "standard","bzero","mir","adam_margin","adam_loss","half","agem"){
   Invoke-Case $seed $method 5
  }
 }
 Write-EventLine "ALL_DONE"
}catch{
 Write-EventLine "STOP $($_.Exception.Message)"
 exit 1
}
