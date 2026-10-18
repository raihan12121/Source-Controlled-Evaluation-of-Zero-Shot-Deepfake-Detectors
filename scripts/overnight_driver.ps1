# Unattended driver: finish the ViT-L/14 reconstruction-negatives run, then its analyses. Keeps the PC awake (per-process request,
# no settings changed), restarts a chunk that stops writing its log for 25 min, and logs to outputs/overnight.log.
$ErrorActionPreference = "Continue"
Add-Type -Namespace W -Name P -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][W.P]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$root = "D:\Final Model train for paper\SANE-CLIP"; Set-Location $root
$py = "C:\Users\Muhammad Raihan\AppData\Local\Programs\Python\Python311\python.exe"
$bash = "C:\Program Files\Git\bin\bash.exe"; if (-not (Test-Path $bash)) { $bash = (Get-Command bash).Source }
$D = "outputs\E0\L14_recon_90ep_seed0"; $log = "outputs\E0\L14_recon_90ep.log"
function Say($m) { "$(Get-Date -Format s) $m" | Add-Content "outputs\overnight.log" }
function Busy { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -match '(train|08_evaluate_all|40_robustness|41_identity)' }) }
Say "driver start"
while (Busy) { Start-Sleep 30; [void][W.P]::SetThreadExecutionState([uint32]2147483649) }   # wait for the chunk already running
while (-not (Test-Path "$D\train_log.json")) {
  Say "chunk start"
  $p = Start-Process $bash -ArgumentList "scripts/resume_l14_recon_90.sh" -PassThru -WindowStyle Hidden
  while (-not $p.HasExited) {
    Start-Sleep 60; [void][W.P]::SetThreadExecutionState([uint32]2147483649)
    $age = ((Get-Date) - (Get-Item $log).LastWriteTime).TotalMinutes
    if ($age -gt 25) { Say "log stale $([int]$age) min: killing hung chunk"; Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -match 'L14_recon_90ep' } | % { Stop-Process -Id $_.ProcessId -Force }; break }
  }
  Start-Sleep 20
  if ((Get-Item $log).LastWriteTime -lt (Get-Date).AddMinutes(-30) -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force }
}
Say "training done; evaluating"
$need = @("ffpp_test","ffpp_faceshifter","celebdf","dfdcp","dfdc","wild","aligned_224","aligned_512") | ? { -not (Test-Path "$D\eval\$_.json") }
if ($need) { & $py scripts/08_evaluate_all.py --ckpt "$D\best.pt" --sets @need *>> $log }
Say "robustness + leakage"
& $py scripts/40_robustness_calibration.py $D *>> "outputs\overnight_analysis.log"
& $py scripts/41_identity_leakage.py $D *>> "outputs\overnight_analysis.log"
Say "ALL DONE"
[void][W.P]::SetThreadExecutionState([uint32]2147483648)
