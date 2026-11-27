# run_detect_v2.ps1 - detector experiment v2 (plan: results\detect_v2\PLAN.md).
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect_v2.ps1
#
# About 13 streams x 20 repetitions x 4000 slots (~1 million slots). v1 took 9 minutes
# for 240,000 slots, so expect roughly 40-60 minutes. Progress prints after every repetition.

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
New-Item -ItemType Directory -Force -Path "..\results\detect_v2" | Out-Null
$log = "..\results\detect_v2\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream_v2.py --narrow ../runs/neural/best.pt --wide ../runs/neural_wide_ds/best.pt `
      --config ../configs/eval_seeds.json --outdir ../results/detect_v2 --reps 20 --slots 2000 | Out-Host
if ($LASTEXITCODE -eq 0) {
    & $Py analyze_detectors_v2.py --dir ../results/detect_v2 --figdir ../figures/detect_v2 | Out-Host
}
Stop-Transcript | Out-Null
