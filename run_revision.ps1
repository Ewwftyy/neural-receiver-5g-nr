# run_revision.ps1 - experiments answering the WCL reviews (see results/revision/PLAN.md).
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_revision.ps1
#
# Stages, in order:
#   0. smoke test (1-2 min): every new piece of code runs once on the GPU; stops if anything fails
#   1. time-domain channel check and interference table (a few minutes)
#   2. train the full neural receiver for 100k steps: narrow and wide, seeds 42, 1, 2, 3 (~9-10 h)
#   3. evaluate all receivers, frequency- and time-domain channel, 5 delay spreads (~4-6 h)
#   4. summarize (seconds)
#   5. detector streams in the time domain with the frozen rule (~1-2 h)
#   6. complexity with the classical front end included (1 min)
# Total roughly 15-18 h. Safe to stop and re-run: finished steps are skipped.

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$Seeds = @(42, 1, 2, 3)
$NeuralArgs = @("--model", "neural", "--width", "64", "--dilations", "1,2,3,2,1,1", "--steps", "100000")
$Scenarios = @("delay_tdlC_100ns", "delay_tdlC_300ns", "delay_tdlC_1000ns", "delay_tdlC_1500ns", "delay_tdlC_2000ns")

function Test-TrainDone($dir, $steps) {
    $log = Join-Path $dir "train_log.csv"
    if (-not (Test-Path (Join-Path $dir "best.pt")) -or -not (Test-Path $log)) { return $false }
    $last = Get-Content $log -Tail 1
    return $last.StartsWith("$steps,")
}

function Invoke-Step($label, $argList) {
    $t0 = Get-Date
    Write-Host ""
    Write-Host ("=" * 70)
    Write-Host ("[{0}] START  {1}" -f (Get-Date -Format "HH:mm:ss"), $label)
    & $Py $argList | Out-Host
    $ok = ($LASTEXITCODE -eq 0)
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $status = if ($ok) { "OK" } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host ("[{0}] {1}  {2}  ({3} min)" -f (Get-Date -Format "HH:mm:ss"), $status, $label, $mins)
    $script:results += [PSCustomObject]@{ Step = $label; Status = $status; Minutes = $mins }
    return $ok
}

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results\revision\eval", "results\detect_td", "figures\revision" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $PSScriptRoot "results\revision\run_log_$stamp.txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$results = @()
$started = Get-Date

# ---------------------------------------------------------------- 0. smoke test
$ok = Invoke-Step "Smoke test" @("evaluate.py", "--config", "../configs/smoke_revision.json", "--domain", "both",
                                  "--models", "nn50_narrow_s42=../runs/neural/best.pt", "hy_narrow_s42=../runs/hybrid_100k/best.pt",
                                  "--out", "../results/revision/smoke.csv")
if (-not $ok) {
    Write-Host "Smoke test failed: nothing else was run. Send the error above to Claude."
    Stop-Transcript | Out-Null
    exit 1
}

# ---------------------------------------------------------------- 1. time-domain check
if (-not (Test-Path "../results/revision/td_check.csv")) {
    $ok = Invoke-Step "Time-domain channel check" @("check_time_domain.py", "--out", "../results/revision/td_check.csv",
                                                     "--figdir", "../figures/revision")
    if (-not $ok) {
        Write-Host "Time-domain verification failed: stopping. Send the error above to Claude."
        Stop-Transcript | Out-Null
        exit 1
    }
} else { Write-Host "SKIP (done): Time-domain channel check" }

# ---------------------------------------------------------------- 2. matched training
$Ranges = @(
    @{ Tag = "narrow"; Config = "../configs/base.json";         Dir = "../runs/neural100k_seed" },
    @{ Tag = "wide";   Config = "../configs/base_wide_ds.json"; Dir = "../runs/neural100k_wide_ds_seed" }
)
foreach ($s in $Seeds) {
    foreach ($r in $Ranges) {
        $dir = "$($r.Dir)$s"
        $label = "Train neural 100k $($r.Tag) seed $s"
        if (Test-TrainDone $dir 100000) { Write-Host "SKIP (done): $label"; continue }
        $null = Invoke-Step $label (@("train.py", "--config", $r.Config) + $NeuralArgs + @("--seed", "$s", "--out", $dir))
    }
}

# ---------------------------------------------------------------- 3. evaluation
$Models = @()
foreach ($s in $Seeds) {
    $Models += "nn100_narrow_s$s=../runs/neural100k_seed$s/best.pt"
    $Models += "nn100_wide_s$s=../runs/neural100k_wide_ds_seed$s/best.pt"
    if ($s -eq 42) {
        $Models += "hy_narrow_s42=../runs/hybrid_100k/best.pt"
        $Models += "hy_wide_s42=../runs/hybrid_wide_ds/best.pt"
    } else {
        $Models += "hy_narrow_s$s=../runs/hybrid_seed$s/best.pt"
        $Models += "hy_wide_s$s=../runs/hybrid_wide_ds_seed$s/best.pt"
    }
}
$Models += "nn50_narrow_s42=../runs/neural/best.pt"
$Models += "nn50_wide_s42=../runs/neural_wide_ds/best.pt"
$missing = $Models | Where-Object { -not (Test-Path ($_.Split("=")[1])) }
if ($missing) {
    Write-Host "Models missing, evaluation skipped (re-run the script after training finishes):"
    $missing | ForEach-Object { Write-Host "   $_" }
} else {
    foreach ($sc in $Scenarios) {
        foreach ($d in @("freq", "time")) {
            $tag = if ($d -eq "freq") { "fd" } else { "td" }
            $out = "../results/revision/eval/eval_$($sc)_$tag.csv"
            $label = "Evaluate $sc $tag"
            if (Test-Path "$out.done") { Write-Host "SKIP (done): $label"; continue }
            $ok = Invoke-Step $label (@("evaluate.py", "--config", "../configs/eval_revision.json", "--scenario", $sc,
                                        "--domain", $d, "--out", $out, "--models") + $Models)
            if ($ok) { New-Item -ItemType File -Force -Path "$out.done" | Out-Null }
        }
    }
    # ------------------------------------------------------------ 4. summary
    $null = Invoke-Step "Summarize revision" @("summarize_revision.py", "--dir", "../results/revision/eval",
                                               "--outdir", "../results/revision", "--figdir", "../figures/revision")
}

# ---------------------------------------------------------------- 5. detector, time domain
$N = "../runs/neural100k_seed42/best.pt"; $W = "../runs/neural100k_wide_ds_seed42/best.pt"
if ((Test-Path $N) -and (Test-Path $W)) {
    $Common = @("--narrow", $N, "--wide", $W, "--config", "../configs/eval_seeds.json",
                "--outdir", "../results/detect_td", "--domain", "time")
    foreach ($suite in @(@("main", 20, 2000, 9101), @("close", 20, 2000, 9102), @("long", 2, 30000, 9103))) {
        $marker = "../results/detect_td/$($suite[0]).done"
        $label = "Detector streams (time domain) $($suite[0])"
        if (Test-Path $marker) { Write-Host "SKIP (done): $label"; continue }
        $ok = Invoke-Step $label (@("detect_stream_v2.py", "--suite", $suite[0]) + $Common +
                                  @("--reps", "$($suite[1])", "--slots", "$($suite[2])", "--seed", "$($suite[3])"))
        if ($ok) { New-Item -ItemType File -Force -Path $marker | Out-Null }
    }
    if ((Test-Path "../results/detect_td/main.done") -and (Test-Path "../results/detect_td/close.done") -and (Test-Path "../results/detect_td/long.done")) {
        $null = Invoke-Step "Frozen rule on time-domain streams" @("confirm_rule.py", "--dir", "../results/detect_td",
                                                                    "--figdir", "../figures/detect_td")
    }
} else { Write-Host "SKIP: detector streams need the seed-42 100k neural receivers" }

# ---------------------------------------------------------------- 6. complexity
if (Test-Path $N) {
    $null = Invoke-Step "Complexity (front end included)" @("complexity.py", "--config", "../configs/base.json",
                                                           "--neural", $N, "--hybrid", "../runs/hybrid_100k/best.pt",
                                                           "--out", "../results/revision/complexity.json")
}

Write-Host ""
Write-Host ("FINISHED in {0} minutes" -f [math]::Round(((Get-Date) - $started).TotalMinutes, 1))
$results | Format-Table -AutoSize
Write-Host "Log saved to: $log"
Stop-Transcript | Out-Null
