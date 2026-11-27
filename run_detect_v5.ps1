# run_detect_v5.ps1 - search for other ways a neural receiver becomes worse than LS
# (results\detect_v5\PLAN.md). Stage 1 screens 54 conditions (~20-25 min); stage 2 confirms
# every lost condition with full streams and scores the frozen rule and Elnashar's method (~30 min).
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect_v5.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$Out = "../results/detect_v5"
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$log = "..\results\detect_v5\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream_v4.py --suite screen  --outdir $Out --reps 4  --before 2000 --seed 5001 | Out-Host
& $Py screen_v5.py --raw "$Out/screen_raw.csv" --out "$Out/screen_summary.csv" | Out-Host
& $Py detect_stream_v4.py --suite confirm --outdir $Out --reps 10 --before 2000 --after 4000 --seed 5002 `
      --screen-file "$Out/screen_summary.csv" | Out-Host
if (Test-Path "$Out/streams_confirm.csv") {
    & $Py analyze_v4.py --dir $Out --figdir ../figures/detect_v5 | Out-Host
}
Stop-Transcript | Out-Null
