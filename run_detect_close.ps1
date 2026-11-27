# run_detect_close.ps1 - adversarial "close-call" streams for the detector experiment v2
# (see results\detect_v2\PLAN.md, change 2). About 15-20 minutes.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect_close.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$log = "..\results\detect_v2\run_log_close_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream_v2.py --suite close --narrow ../runs/neural/best.pt --wide ../runs/neural_wide_ds/best.pt `
      --config ../configs/eval_seeds.json --outdir ../results/detect_v2 --reps 20 --slots 2000 --seed 4242 | Out-Host
if ($LASTEXITCODE -eq 0) {
    & $Py analyze_detectors_v2.py --dir ../results/detect_v2 --figdir ../figures/detect_v2 | Out-Host
}
Stop-Transcript | Out-Null
