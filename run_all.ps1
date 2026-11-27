# run_all.ps1 - run a whole experiment sequence unattended.
#
# Put this in D:\Research\NRX\nrx_project and run it from PowerShell:
#     cd D:\Research\NRX\nrx_project
#     .\run_all.ps1
#
# If PowerShell refuses to run it ("running scripts is disabled"), use:
#     powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#
# Everything it prints also goes to results\run_log_<timestamp>.txt, so nothing is
# lost if the window scrolls. Each step reports OK or FAILED and the script keeps
# going, so one broken step does not waste the whole night.

# ---------------------------------------------------------------- settings
$Py      = "D:\Research\venvs\nrx\Scripts\python.exe"        # PyTorch environment
$PyTf    = "D:\Research\venvs\tfread\Scripts\python.exe"     # TensorFlow environment (converter only)
$Neural  = "../runs/neural_wide_ds/best.pt"
$Hybrid  = "../runs/hybrid_wide_ds/best.pt"

# The steps to run, in order. Comment out what you do not need.
# Each entry is: a label, the interpreter, and the arguments.
$Steps = @(
    @{ Label = "Convert measured channels (co-located antennas 58,12)"; Exe = $PyTf; Args = @(
        "../tools/dichasus_to_npz.py", "--tfrecord", "../data/raw/dichasus-ad25.tfrecords",
        "--out", "../data/dichasus_ad25.npz", "--antennas", "58", "12") },

    @{ Label = "Check converted channels (co-located)"; Exe = $Py; Args = @(
        "check_external_channels.py", "--npz", "../data/dichasus_ad25.npz",
        "--outdir", "../figures/dichasus") },

    @{ Label = "Split measured channels (co-located antennas)"; Exe = $Py; Args = @(
        "make_measured_configs.py", "--npz", "../data/dichasus_ad25.npz",
        "--split-ns", "1000", "--ebno-max", "20") },

    @{ Label = "Evaluate on measured channels (co-located)"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/eval_measured.json",
        "--neural", $Neural, "--hybrid", $Hybrid, "--out", "../results/eval_measured.csv") },

    @{ Label = "Summarize measured (co-located)"; Exe = $Py; Args = @(
        "summarize_results.py", "--csv", "../results/eval_measured.csv",
        "--out", "../results/measured_summary.csv") },

    @{ Label = "Plot measured (co-located)"; Exe = $Py; Args = @(
        "plot_results.py", "--csv", "../results/eval_measured.csv", "--outdir", "../figures/measured") },

    @{ Label = "Convert measured channels (distributed antennas 58,26)"; Exe = $PyTf; Args = @(
        "../tools/dichasus_to_npz.py", "--tfrecord", "../data/raw/dichasus-ad25.tfrecords",
        "--out", "../data/dichasus_ad25_dist.npz", "--antennas", "58", "26") },

    @{ Label = "Split measured channels (distributed)"; Exe = $Py; Args = @(
        "make_measured_configs.py", "--npz", "../data/dichasus_ad25_dist.npz",
        "--split-ns", "1000", "--ebno-max", "20", "--tag", "distributed",
        "--config-out", "../configs/eval_measured_dist.json") },

    @{ Label = "Evaluate on measured channels (distributed)"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/eval_measured_dist.json",
        "--neural", $Neural, "--hybrid", $Hybrid, "--out", "../results/eval_measured_dist.csv") },

    @{ Label = "Summarize measured (distributed)"; Exe = $Py; Args = @(
        "summarize_results.py", "--csv", "../results/eval_measured_dist.csv",
        "--out", "../results/measured_dist_summary.csv") },

    @{ Label = "Plot measured (distributed)"; Exe = $Py; Args = @(
        "plot_results.py", "--csv", "../results/eval_measured_dist.csv",
        "--outdir", "../figures/measured_dist") }
)

# ---------------------------------------------------------------- runner
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $PSScriptRoot "results\run_log_$stamp.txt"
Start-Transcript -Path $log | Out-Null

# Keep the machine awake while the script runs (display may still sleep).
$prevSleep = (powercfg /getactivescheme)
powercfg /change standby-timeout-ac 0 | Out-Null

Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$started = Get-Date
$results = @()

foreach ($step in $Steps) {
    $t0 = Get-Date
    Write-Host ""
    Write-Host ("=" * 70)
    Write-Host ("[{0}] START  {1}" -f (Get-Date -Format "HH:mm:ss"), $step.Label)
    Write-Host ("=" * 70)

    & $step.Exe $step.Args
    $ok = ($LASTEXITCODE -eq 0)
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $status = if ($ok) { "OK" } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host ("[{0}] {1}  {2}  ({3} min)" -f (Get-Date -Format "HH:mm:ss"), $status, $step.Label, $mins)
    $results += [PSCustomObject]@{ Step = $step.Label; Status = $status; Minutes = $mins }
}

Write-Host ""
Write-Host ("=" * 70)
Write-Host ("FINISHED in {0} minutes" -f [math]::Round(((Get-Date) - $started).TotalMinutes, 1))
$results | Format-Table -AutoSize
Write-Host "Log saved to: $log"
Stop-Transcript | Out-Null
