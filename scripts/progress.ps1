# Show where the overnight ViT-L/14 run is: epoch, chunk time, GPU, driver log.  Run:  pwsh scripts/progress.ps1
Set-Location "D:\Final Model train for paper\SANE-CLIP"
$log = "outputs\E0\L14_recon_90ep.log"
$e = (Select-String -Path $log -Pattern '^\{"epoch": (\d+)' | select -Last 1).Matches.Groups[1].Value
"Epochs finished: $([int]$e + 1) / 90   (last epoch finished at $((Get-Item $log).LastWriteTime.ToString('HH:mm:ss')), now $(Get-Date -Format HH:mm:ss))"
"Chunks paused so far: $((Select-String -Path $log -Pattern 'time budget').Count)"
"GPU: " + (nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)
"--- driver log ---"; Get-Content outputs\overnight.log -Tail 5
