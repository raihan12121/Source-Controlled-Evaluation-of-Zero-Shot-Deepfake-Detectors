# Prune DFDCP to the test-set keep-list (data/keep_lists/dfdcp_test_keep.csv).
#
# Deletes, in method_A, method_B and original_videos, every folder under frames\ and landmarks\
# whose name is NOT in the keep-list (expected: 4,407 folders from each of frames and landmarks,
# 8,814 in total; 654 are kept in each). Nothing else is touched.
#
# Default is a DRY RUN that only prints counts. Pass -Execute to actually delete (permanent).
#   powershell -ExecutionPolicy Bypass -File scripts\prune_dfdcp.ps1            # dry run
#   powershell -ExecutionPolicy Bypass -File scripts\prune_dfdcp.ps1 -Execute   # delete
param([switch]$Execute)

$project = Split-Path -Parent $PSScriptRoot
$root = Join-Path $project "Datasets\deepfake-benchmark-dfdcp"
$keepCsv = Join-Path $project "data\keep_lists\dfdcp_test_keep.csv"

if (-not (Test-Path -LiteralPath $root))    { throw "Not found: $root" }
if (-not (Test-Path -LiteralPath $keepCsv)) { throw "Not found: $keepCsv" }

$keep = @{}
foreach ($r in (Import-Csv $keepCsv)) { $keep["$($r.subset)|$($r.frame_dir)"] = 1 }
Write-Host "keep-list entries: $($keep.Count) (expected 654)"
if ($keep.Count -ne 654) { throw "Keep-list size is not 654; refusing to continue." }

$toDelete = @()
foreach ($sub in "method_A", "method_B", "original_videos") {
    foreach ($kind in "frames", "landmarks") {
        $dirs = Get-ChildItem -LiteralPath (Join-Path $root "$sub\$kind") -Directory
        $del  = $dirs | Where-Object { -not $keep.ContainsKey("$sub|$($_.Name)") }
        Write-Host ("{0}\{1}: total {2}  keep {3}  delete {4}" -f $sub, $kind, $dirs.Count, ($dirs.Count - $del.Count), $del.Count)
        $toDelete += $del
    }
}
Write-Host "TOTAL folders to delete: $($toDelete.Count) (expected 8814)"
if ($toDelete.Count -ne 8814) { throw "Delete count is not 8814; refusing to continue." }

if (-not $Execute) { Write-Host "Dry run only. Re-run with -Execute to delete."; return }

$n = 0; $failed = 0
foreach ($d in $toDelete) {
    try { Remove-Item -LiteralPath $d.FullName -Recurse -Force -ErrorAction Stop; $n++ }
    catch { $failed++; Write-Warning "failed: $($d.FullName)" }
}
Write-Host "deleted: $n  failed: $failed"
