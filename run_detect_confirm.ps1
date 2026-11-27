# run_detect_confirm.ps1 - confirmation run for the frozen shadow-LS rule
# (results\detect_confirm\RULE.md). New random seeds, so none of this data was seen before
# the rule was fixed. About 45 minutes.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_detect_confirm.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$Out = "../results/detect_confirm"
$Common = @("--narrow", "../runs/neural/best.pt", "--wide", "../runs/neural_wide_ds/best.pt",
            "--config", "../configs/eval_seeds.json", "--outdir", $Out)
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$log = "..\results\detect_confirm\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null

& $Py detect_stream_v2.py --suite main  @Common --reps 20 --slots 2000  --seed 9001 | Out-Host
& $Py detect_stream_v2.py --suite close @Common --reps 20 --slots 2000  --seed 9002 | Out-Host
& $Py detect_stream_v2.py --suite long  @Common --reps 2  --slots 30000 --seed 9003 | Out-Host
& $Py confirm_rule.py --dir $Out --figdir ../figures/detect_confirm | Out-Host
Stop-Transcript | Out-Null
