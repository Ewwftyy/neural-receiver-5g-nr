# run_followup2.ps1 - close the gaps the first follow-up run exposed.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_followup2.ps1
#
# The first run showed online CRC adaptation recovering almost all of the
# out-of-coverage loss (BLER 0.289 -> 0.031 at 2000 ns in 16k slots). Three
# things it could not tell us, in order of importance:
#
#   1. Whether adapting to 1000-2000 ns broke anything else. The forgetting
#      check in the first run was vacuous: in-coverage BLER was 0.0000 before
#      and after, because it ran at 8 dB where there is nothing left to lose.
#      Fixed here by re-running the full original sweeps with the adapted
#      checkpoint and diffing against the frozen model's numbers.
#
#   2. How fast the recovery actually is. Almost all of it happened inside the
#      first round, so the per-round log cannot resolve it. Fixed by evaluating
#      every 10 steps (640 slots) instead of every 250.
#
#   3. Whether the CRC gate matters. At 8 dB it accepted 94-99 % of slots and
#      the labels were almost always right, so gated, ungated and true-label
#      adaptation were indistinguishable. Fixed by adapting at 4 dB, where the
#      receiver starts around 50 % BLER, and on a high-Doppler channel, which
#      fails for a different reason than long delay spread.

# ---------------------------------------------------------------- settings
$Py      = "D:\Research\venvs\nrx\Scripts\python.exe"
$Frozen  = "../runs/neural/best.pt"
$Adapted = "../runs/adapt_neural/adapted_crc.pt"

$Steps = @(

    # ========================================= 1. did adaptation break anything?
    @{ Label = "Forgetting check: adapted model on the original speed/delay sweep"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/eval_sweep.json", "--neural", $Adapted,
        "--out", "../results/eval_sweep_adapted.csv") },

    @{ Label = "Forgetting check: adapted model on the extreme conditions"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/eval_extreme.json", "--neural", $Adapted,
        "--out", "../results/eval_extreme_adapted.csv") },

    @{ Label = "Summarize adapted sweep"; Exe = $Py; Args = @(
        "summarize_results.py", "--csv", "../results/eval_sweep_adapted.csv",
        "--out", "../results/sweep_adapted_summary.csv") },

    @{ Label = "Summarize adapted extreme"; Exe = $Py; Args = @(
        "summarize_results.py", "--csv", "../results/eval_extreme_adapted.csv",
        "--out", "../results/extreme_adapted_summary.csv") },

    # ========================================= 2. how fast is the recovery?
    # 20 evaluations of 10 steps each: resolves the first 12,800 slots.
    @{ Label = "Adaptation speed: evaluate every 640 slots"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", $Frozen, "--mode", "crc", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "1000,1500,2000", "--ebno", "8",
        "--rounds", "20", "--steps-per-round", "10", "--eval-blocks", "2048",
        "--classical-blocks", "512",
        "--out", "../results/adapt_fast_crc.csv") },

    # ========================================= 3. a hard operating point
    # 4 dB: the frozen receiver starts around 50 % BLER out of coverage, so the
    # CRC gate rejects a large and non-random fraction of slots.
    @{ Label = "Hard point 4 dB: CRC-gated"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", $Frozen, "--mode", "crc", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "1000,1500,2000", "--ebno", "4",
        "--out", "../results/adapt4_crc.csv") },

    @{ Label = "Hard point 4 dB: no CRC gate"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", $Frozen, "--mode", "all", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "1000,1500,2000", "--ebno", "4",
        "--out", "../results/adapt4_all.csv") },

    @{ Label = "Hard point 4 dB: true labels"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", $Frozen, "--mode", "oracle", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "1000,1500,2000", "--ebno", "4",
        "--out", "../results/adapt4_oracle.csv") },

    # High Doppler: 30-60 m/s at 100 ns. Fails for a different reason than long
    # delay spread, and the speed is drawn per slot so the mixture is genuinely
    # mixed within every batch.
    @{ Label = "High Doppler 30-60 m/s: CRC-gated"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_high_doppler.json",
        "--checkpoint", $Frozen, "--mode", "crc", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "none", "--ebno", "6",
        "--out", "../results/adapt_doppler_crc.csv", "--save", "../runs/adapt_doppler") },

    @{ Label = "High Doppler 30-60 m/s: no CRC gate"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_high_doppler.json",
        "--checkpoint", $Frozen, "--mode", "all", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "none", "--ebno", "6",
        "--out", "../results/adapt_doppler_all.csv") },

    @{ Label = "High Doppler 30-60 m/s: true labels"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_high_doppler.json",
        "--checkpoint", $Frozen, "--mode", "oracle", "--reference", "incov_100ns_3mps",
        "--adapt-ds", "none", "--ebno", "6",
        "--out", "../results/adapt_doppler_oracle.csv") },

    # And the same forgetting check for the Doppler-adapted model.
    @{ Label = "Forgetting check: Doppler-adapted model on the original sweep"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/eval_sweep.json",
        "--neural", "../runs/adapt_doppler/adapted_crc.pt",
        "--out", "../results/eval_sweep_adapted_doppler.csv") },

    @{ Label = "Summarize Doppler-adapted sweep"; Exe = $Py; Args = @(
        "summarize_results.py", "--csv", "../results/eval_sweep_adapted_doppler.csv",
        "--out", "../results/sweep_adapted_doppler_summary.csv") }
)

# ---------------------------------------------------------------- runner
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $PSScriptRoot "results\run_log_$stamp.txt"
Start-Transcript -Path $log | Out-Null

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
