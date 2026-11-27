# run_detect_v4.ps1 - detector study v4 (results\detect_v4\PLAN.md): 3-second detection window,
# hybrid receiver, new failure causes (phase noise, IQ, clipping, interference), measured DICHASUS
# channels, and Elnashar's detect-and-rollback reproduced for comparison. Roughly 2 hours.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect_v4.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$Out = "../results/detect_v4"
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$log = "..\results\detect_v4\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream_v4.py --suite dichasus --outdir $Out --reps 10 --before 2000 --after 2000 --seed 4004 | Out-Host
& $Py detect_stream_v4.py --suite hybrid   --outdir $Out --reps 10 --before 2000 --after 2000 --seed 4002 | Out-Host
& $Py detect_stream_v4.py --suite impair   --outdir $Out --reps 10 --before 2000 --after 4000 --seed 4003 | Out-Host
& $Py detect_stream_v4.py --suite after3s  --outdir $Out --reps 20 --before 2000 --after 6000 --seed 4001 | Out-Host
& $Py analyze_v4.py --dir $Out --figdir ../figures/detect_v4 | Out-Host
Stop-Transcript | Out-Null
