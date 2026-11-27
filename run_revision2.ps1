# run_revision2.ps1 - second revision run (see results/revision2/PLAN.md).
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_revision2.ps1
#
# Order (about 20-22 h in total; re-run the same command to resume, finished steps are skipped):
#   0. smoke test (2-3 min)
#   1. B6 LoS pitfall (~10 min)        2. B4 measured channels (~40 min)
#   3. B1 training length (~1.5 h)     4. B3 mobility (~2 h)
#   5. B2 channel profiles (~6 h)      6. train one-DMRS receivers, seeds 1-3 (~9 h)
#   7. B5 sparse pilots (~3 h)         8. summaries (seconds)

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$Seeds = @(42, 1, 2, 3)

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

function Test-TrainDone($dir, $steps) {
    $log = Join-Path $dir "train_log.csv"
    if (-not (Test-Path (Join-Path $dir "best.pt")) -or -not (Test-Path $log)) { return $false }
    return (Get-Content $log -Tail 1).StartsWith("$steps,")
}

# evaluate every scenario of a config into results/revision2/<block>/<scenario>.csv
function Invoke-Block($block, $config, $scenarios, $domain, $models) {
    New-Item -ItemType Directory -Force -Path "../results/revision2/$block" | Out-Null
    foreach ($sc in $scenarios) {
        $out = "../results/revision2/$block/$sc.csv"
        $label = "$block $sc"
        if (Test-Path "$out.done") { Write-Host "SKIP (done): $label"; continue }
        $a = @("evaluate.py", "--config", $config, "--scenario", $sc, "--out", $out)
        if ($domain) { $a += @("--domain", $domain) }
        if ($models.Count -gt 0) { $a += @("--models") + $models }
        $ok = Invoke-Step $label $a
        if ($ok) { New-Item -ItemType File -Force -Path "$out.done" | Out-Null }
    }
    $null = Invoke-Step "Summarize $block" @("summarize_rev2.py", "--dir", "../results/revision2/$block",
                                             "--out", "../results/revision2/$block/summary.csv")
}

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results\revision2" | Out-Null
$log = Join-Path $PSScriptRoot "results\revision2\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$results = @()
$started = Get-Date

$ok = Invoke-Step "Write configs" @("make_revision2_configs.py")
$ok = $ok -and (Invoke-Step "Smoke test" @("evaluate.py", "--config", "../configs/smoke_revision.json", "--domain", "time",
                                            "--models", "nn100_narrow_s42=../runs/neural100k_seed42/best.pt",
                                            "--out", "../results/revision2/smoke.csv"))
if (-not $ok) { Write-Host "Setup failed: nothing else was run. Send the error above to Claude."; Stop-Transcript | Out-Null; exit 1 }

# matched receivers from revision run 1
$Matched = @()
foreach ($s in $Seeds) {
    $Matched += "nn100_narrow_s$s=../runs/neural100k_seed$s/best.pt"
    $Matched += "nn100_wide_s$s=../runs/neural100k_wide_ds_seed$s/best.pt"
    if ($s -eq 42) { $Matched += "hy_narrow_s42=../runs/hybrid_100k/best.pt"; $Matched += "hy_wide_s42=../runs/hybrid_wide_ds/best.pt" }
    else { $Matched += "hy_narrow_s$s=../runs/hybrid_seed$s/best.pt"; $Matched += "hy_wide_s$s=../runs/hybrid_wide_ds_seed$s/best.pt" }
}
$Len = @("nn50_narrow_s42=../runs/neural/best.pt", "nn50_wide_s42=../runs/neural_wide_ds/best.pt")
foreach ($s in 1, 2, 3) {
    $Len += "nn50_narrow_s$s=../runs/neural_seed$s/best.pt"
    $Len += "nn50_wide_s$s=../runs/neural_wide_ds_seed$s/best.pt"
}

Invoke-Block "los"      "../configs/eval_rev2_los.json"      @("los_tdlD_30mps_clean") "time" @()
Invoke-Block "measured" "../configs/eval_rev2_measured.json" @("measured_clean", "measured_impaired") $null $Matched
Invoke-Block "length"   "../configs/eval_rev2_length.json"   @("delay_tdlC_100ns", "delay_tdlC_300ns", "delay_tdlC_1000ns", "delay_tdlC_1500ns", "delay_tdlC_2000ns") "time" $Len
Invoke-Block "mobility" "../configs/eval_rev2_mobility.json" @("speed_tdlC_30mps", "speed_tdlC_45mps", "speed_tdlC_60mps") "time" $Matched
Invoke-Block "profiles" "../configs/eval_rev2_profiles.json" @("profile_tdlA_300ns", "profile_tdlA_1000ns", "profile_tdlA_2000ns",
                                                               "profile_tdlB_300ns", "profile_tdlB_1000ns", "profile_tdlB_2000ns",
                                                               "profile_tdlD_300ns", "profile_tdlD_1000ns", "profile_tdlD_2000ns") "time" $Matched

# one-DMRS receivers, seeds 1-3 (seed 42 exists: runs/neural_1dmrs, runs/hybrid_1dmrs)
foreach ($s in 1, 2, 3) {
    $jobs = @(@{ Dir = "../runs/neural_1dmrs_seed$s"; Args = @("--model", "neural", "--width", "64", "--dilations", "1,2,3,2,1,1") },
              @{ Dir = "../runs/hybrid_1dmrs_seed$s"; Args = @("--model", "hybrid") })
    foreach ($j in $jobs) {
        $label = "Train $(Split-Path $j.Dir -Leaf)"
        if (Test-TrainDone $j.Dir 100000) { Write-Host "SKIP (done): $label"; continue }
        $null = Invoke-Step $label (@("train.py", "--config", "../configs/base_1dmrs.json") + $j.Args +
                                    @("--steps", "100000", "--seed", "$s", "--out", $j.Dir))
    }
}
$One = @("nn1d_onedmrs_s42=../runs/neural_1dmrs/best.pt", "hy1d_onedmrs_s42=../runs/hybrid_1dmrs/best.pt")
foreach ($s in 1, 2, 3) {
    $One += "nn1d_onedmrs_s$s=../runs/neural_1dmrs_seed$s/best.pt"
    $One += "hy1d_onedmrs_s$s=../runs/hybrid_1dmrs_seed$s/best.pt"
}
$missing = $One | Where-Object { -not (Test-Path ($_.Split("=")[1])) }
if ($missing) { Write-Host "One-DMRS receivers missing, B5 skipped: $missing" }
else {
    Invoke-Block "onedmrs" "../configs/eval_rev2_1dmrs.json" @("onedmrs_tdlC_3mps", "onedmrs_tdlC_10mps", "onedmrs_tdlC_20mps",
                                                               "onedmrs_tdlC_30mps", "onedmrs_tdlC_45mps", "onedmrs_tdlD_30mps") "time" $One
}

Write-Host ""
Write-Host ("FINISHED in {0} minutes" -f [math]::Round(((Get-Date) - $started).TotalMinutes, 1))
$results | Format-Table -AutoSize
Write-Host "Log saved to: $log"
Stop-Transcript | Out-Null
