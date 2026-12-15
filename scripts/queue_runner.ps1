# Detached sequential job queue. Reads outputs/queue.txt (one bash command per line, '#' = comment), runs each one after the
# GPU is free, keeps the PC awake (per-process request), logs to outputs/queue.log, records finished lines in outputs/queue_done.txt
# so the runner can be restarted safely. Lines may be added to queue.txt while it runs; it exits when nothing is left.
Add-Type -Namespace W -Name P -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
function Awake { [void][W.P]::SetThreadExecutionState([uint32]2147483649) }
Awake
Set-Location "D:\Final Model train for paper\SANE-CLIP"
$env:SANECLIP_MAX_WORKERS = "2"   # cap data-loader processes (memory-commit limit)
$bash = "C:\Program Files\Git\bin\bash.exe"
function Say($m) { "$(Get-Date -Format s) $m" | Add-Content "outputs\queue.log" }
function Busy { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -match '(train\.py|08_evaluate_all|40_robustness|41_identity|_eval\.py|10_univfd)' }).Count -gt 0 }
Say "runner start"
while ($true) {
  $done = @(Get-Content outputs\queue_done.txt -ErrorAction SilentlyContinue)
  $next = Get-Content outputs\queue.txt | ? { $_.Trim() -and -not $_.StartsWith('#') -and ($done -notcontains $_) } | Select -First 1
  if (-not $next) { break }
  while (Busy) { Start-Sleep 30; Awake }
  $ok = $false
  foreach ($workers in @("2", "1", "0")) {   # retry with fewer loader processes: the usual failure is the Windows memory-commit limit
    $env:SANECLIP_MAX_WORKERS = $workers
    Say "START (workers<=$workers): $next"
    [IO.File]::WriteAllText("$PWD\outputs\_job.sh", $next + "`n")   # quoting-safe: run the line as a script file
    $p = Start-Process $bash -ArgumentList 'outputs/_job.sh' -PassThru -WindowStyle Hidden
    while (-not $p.HasExited) { Start-Sleep 60; Awake }
    Say "EXIT $($p.ExitCode): $next"
    if ($p.ExitCode -eq 0) { $ok = $true; break }
    Start-Sleep 60
  }
  if ($ok) { Add-Content outputs\queue_done.txt $next } else { Say "FAILED 3 times, stopping queue"; break }
}
Say "runner finished"
[void][W.P]::SetThreadExecutionState([uint32]2147483648)
