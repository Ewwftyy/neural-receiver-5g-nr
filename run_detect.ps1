# run_detect.ps1 - out-of-range detector experiment (run AFTER run_seeds.ps1 has finished,
# so the two jobs do not fight over the GPU).
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect.ps1
#
# Step 1 simulates the slot streams (calibration + 6 streams x 10 repetitions x 4000 slots).
# Step 2 scores five detectors offline. Re-running step 2 alone is fast:
#     cd scripts;  python analyze_detectors.py --dir ../results/detect --figdir ../figures/detect

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
New-Item -ItemType Directory -Force -Path "..\results\detect" | Out-Null
$log = "..\results\detect\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream.py --narrow ../runs/neural/best.pt --wide ../runs/neural_wide_ds/best.pt `
      --config ../configs/eval_seeds.json --outdir ../results/detect --reps 10 --slots 2000
if ($LASTEXITCODE -eq 0) {
    & $Py analyze_detectors.py --dir ../results/detect --figdir ../figures/detect
}
Stop-Transcript | Out-Null
