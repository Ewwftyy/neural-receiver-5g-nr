# run_followup.ps1 - the two follow-up studies, unattended.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_followup.ps1
#
# Study B (online self-adaptation) runs first because it only needs checkpoints
# that already exist, so there is a result within the hour. Study A (pilot
# overhead) then trains the five missing receivers and evaluates all four DMRS
# densities, which is the overnight part.
#
# Everything printed also goes to results\run_log_<timestamp>.txt. Each step
# reports OK or FAILED and the script carries on, so one broken step does not
# waste the night.

# ---------------------------------------------------------------- settings
$Py = "D:\Research\venvs\nrx\Scripts\python.exe"

$NeuralArgs = @("--model", "neural", "--width", "64", "--dilations", "1,2,3,2,1,1")
$HybridArgs = @("--model", "hybrid", "--width", "32", "--dilations", "1,2,3,1")

$Steps = @(

    # ============================================================ Study B: self-adaptation
    # Narrow-trained 2-DMRS receiver, deployed at 1000-2000 ns delay spread.
    # Round 0 of each run is the frozen baseline, so no separate control is needed.

    @{ Label = "Adapt: CRC-gated (the deployable scheme)"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", "../runs/neural/best.pt", "--mode", "crc",
        "--reference", "incov_100ns_3mps", "--adapt-ds", "1000,1500,2000", "--ebno", "8",
        "--out", "../results/adapt_crc.csv", "--save", "../runs/adapt_neural") },

    @{ Label = "Adapt: no CRC gate (shows what the gate buys)"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", "../runs/neural/best.pt", "--mode", "all",
        "--reference", "incov_100ns_3mps", "--adapt-ds", "1000,1500,2000", "--ebno", "8",
        "--out", "../results/adapt_all.csv") },

    @{ Label = "Adapt: true labels (upper bound)"; Exe = $Py; Args = @(
        "adapt_online.py", "--config", "../configs/adapt_out_of_coverage.json",
        "--checkpoint", "../runs/neural/best.pt", "--mode", "oracle",
        "--reference", "incov_100ns_3mps", "--adapt-ds", "1000,1500,2000", "--ebno", "8",
        "--out", "../results/adapt_oracle.csv") },

    # ============================================================ Study A: pilot overhead
    @{ Label = "Generate matched DMRS configs"; Exe = $Py; Args = @(
        "make_dmrs_configs.py", "--base-config", "../configs/base.json", "--outdir", "../configs") },

    # The existing runs/neural_1dmrs and runs/hybrid_1dmrs were trained WITHOUT
    # frequency offset in the mixture, unlike the 2-DMRS models, so they cannot
    # be reused here: they would be handicapped on the CFO-impaired evaluation.
    @{ Label = "Train neural, 1 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs1_train.json", "--out", "../runs/neural_dmrs1") + $NeuralArgs },

    @{ Label = "Train hybrid, 1 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs1_train.json", "--out", "../runs/hybrid_dmrs1") + $HybridArgs },

    # 2 DMRS: runs/hybrid_100k is already base.json at 100k steps, so only the
    # neural receiver needs the matching 100k budget (runs/neural is 50k).
    @{ Label = "Train neural, 2 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs2_train.json", "--out", "../runs/neural_dmrs2") + $NeuralArgs },

    @{ Label = "Train neural, 3 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs3_train.json", "--out", "../runs/neural_dmrs3") + $NeuralArgs },

    @{ Label = "Train hybrid, 3 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs3_train.json", "--out", "../runs/hybrid_dmrs3") + $HybridArgs },

    @{ Label = "Train neural, 4 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs4_train.json", "--out", "../runs/neural_dmrs4") + $NeuralArgs },

    @{ Label = "Train hybrid, 4 DMRS, 100k steps"; Exe = $Py; Args = @(
        "train.py", "--config", "../configs/dmrs4_train.json", "--out", "../runs/hybrid_dmrs4") + $HybridArgs },

    # Link budget of each density: transport block size and the Eb/N0 -> SNR offset.
    @{ Label = "Link budget, 1 DMRS"; Exe = $Py; Args = @(
        "report_system_info.py", "--config", "../configs/dmrs1_eval.json", "--out", "../results/sysinfo_dmrs1.json") },
    @{ Label = "Link budget, 2 DMRS"; Exe = $Py; Args = @(
        "report_system_info.py", "--config", "../configs/dmrs2_eval.json", "--out", "../results/sysinfo_dmrs2.json") },
    @{ Label = "Link budget, 3 DMRS"; Exe = $Py; Args = @(
        "report_system_info.py", "--config", "../configs/dmrs3_eval.json", "--out", "../results/sysinfo_dmrs3.json") },
    @{ Label = "Link budget, 4 DMRS"; Exe = $Py; Args = @(
        "report_system_info.py", "--config", "../configs/dmrs4_eval.json", "--out", "../results/sysinfo_dmrs4.json") },

    # Matched BLER sweeps: every density, both impairment settings.
    @{ Label = "Evaluate 1 DMRS, no CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs1_eval_nocfo.json",
        "--neural", "../runs/neural_dmrs1/best.pt", "--hybrid", "../runs/hybrid_dmrs1/best.pt",
        "--out", "../results/eval_nocfo_dmrs1.csv") },
    @{ Label = "Evaluate 2 DMRS, no CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs2_eval_nocfo.json",
        "--neural", "../runs/neural_dmrs2/best.pt", "--hybrid", "../runs/hybrid_100k/best.pt",
        "--out", "../results/eval_nocfo_dmrs2.csv") },
    @{ Label = "Evaluate 3 DMRS, no CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs3_eval_nocfo.json",
        "--neural", "../runs/neural_dmrs3/best.pt", "--hybrid", "../runs/hybrid_dmrs3/best.pt",
        "--out", "../results/eval_nocfo_dmrs3.csv") },
    @{ Label = "Evaluate 4 DMRS, no CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs4_eval_nocfo.json",
        "--neural", "../runs/neural_dmrs4/best.pt", "--hybrid", "../runs/hybrid_dmrs4/best.pt",
        "--out", "../results/eval_nocfo_dmrs4.csv") },

    @{ Label = "Throughput analysis, no CFO"; Exe = $Py; Args = @(
        "analyze_throughput.py", "--dmrs", "1,2,3,4", "--results-dir", "../results",
        "--prefix", "eval_nocfo_dmrs", "--out", "../results/throughput_nocfo.csv",
        "--figdir", "../figures/throughput_nocfo") },

    @{ Label = "Evaluate 1 DMRS, with CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs1_eval.json",
        "--neural", "../runs/neural_dmrs1/best.pt", "--hybrid", "../runs/hybrid_dmrs1/best.pt",
        "--out", "../results/eval_cfo_dmrs1.csv") },
    @{ Label = "Evaluate 2 DMRS, with CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs2_eval.json",
        "--neural", "../runs/neural_dmrs2/best.pt", "--hybrid", "../runs/hybrid_100k/best.pt",
        "--out", "../results/eval_cfo_dmrs2.csv") },
    @{ Label = "Evaluate 3 DMRS, with CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs3_eval.json",
        "--neural", "../runs/neural_dmrs3/best.pt", "--hybrid", "../runs/hybrid_dmrs3/best.pt",
        "--out", "../results/eval_cfo_dmrs3.csv") },
    @{ Label = "Evaluate 4 DMRS, with CFO"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/dmrs4_eval.json",
        "--neural", "../runs/neural_dmrs4/best.pt", "--hybrid", "../runs/hybrid_dmrs4/best.pt",
        "--out", "../results/eval_cfo_dmrs4.csv") },

    @{ Label = "Throughput analysis, with CFO"; Exe = $Py; Args = @(
        "analyze_throughput.py", "--dmrs", "1,2,3,4", "--results-dir", "../results",
        "--prefix", "eval_cfo_dmrs", "--out", "../results/throughput_cfo.csv",
        "--figdir", "../figures/throughput_cfo") }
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
