# run_detect_v3.ps1 - robustness test of the frozen shadow rule (results\detect_v3\PLAN.md):
# time-correlated channels, Doppler and pilot-layout mismatch, LS and LMMSE fallbacks.
# Roughly 1.5-2 hours. Starts with a sanity check of the correlated channel and stops if it fails.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect_v3.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$Out = "../results/detect_v3"
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$log = "..\results\detect_v3\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream_v3.py --suite sanity --outdir $Out --seed 3000 | Out-Host
if ($LASTEXITCODE -ne 0) {
    Write-Host "SANITY CHECK FAILED - stopping. Send results\detect_v3\sanity.csv and this log to Claude."
    Stop-Transcript | Out-Null
    exit 1
}
& $Py detect_stream_v3.py --suite corr_main  --outdir $Out --reps 20 --slots 2000  --seed 3001 | Out-Host
& $Py detect_stream_v3.py --suite corr_close --outdir $Out --reps 20 --slots 2000  --seed 3002 | Out-Host
& $Py detect_stream_v3.py --suite mismatch   --outdir $Out --reps 20 --slots 2000  --seed 3003 | Out-Host
& $Py detect_stream_v3.py --suite corr_long  --outdir $Out --reps 2  --slots 30000 --seed 3004 | Out-Host
& $Py confirm_rule_v3.py --dir $Out --figdir ../figures/detect_v3 | Out-Host
Stop-Transcript | Out-Null
