# run_revision3.ps1 - check run with the corrected (exact joint) LMMSE baseline
# (see results/revision3/PLAN.md). No training; about 12-14 h. Re-run the same command to resume.
# Starts with 13 sanity checks and 27 known-answer tests (about 3 min); a single failure stops the run.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_revision3.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$Seeds = @(42, 1, 2, 3)
$EvalSeed = "777"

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

function Invoke-Block($block, $config, $scenarios, $domain, $models) {
    New-Item -ItemType Directory -Force -Path "../results/revision3/$block" | Out-Null
    foreach ($sc in $scenarios) {
        $out = "../results/revision3/$block/$sc.csv"
        $label = "$block $sc"
        if (Test-Path "$out.done") { Write-Host "SKIP (done): $label"; continue }
        $a = @("evaluate.py", "--config", $config, "--scenario", $sc, "--out", $out, "--seed", $EvalSeed)
        if ($domain) { $a += @("--domain", $domain) }
        if ($models.Count -gt 0) { $a += @("--models") + $models }
        $ok = Invoke-Step $label $a
        if ($ok) { New-Item -ItemType File -Force -Path "$out.done" | Out-Null }
    }
    $null = Invoke-Step "Summarize $block" @("summarize_rev2.py", "--dir", "../results/revision3/$block",
                                             "--out", "../results/revision3/$block/summary.csv")
}

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results\revision3" | Out-Null
$log = Join-Path $PSScriptRoot "results\revision3\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$results = @()
$started = Get-Date

$ok = Invoke-Step "Write configs" @("make_revision3_configs.py")
# every check must pass before anything is simulated
$ok = $ok -and (Invoke-Step "Sanity checks (13)" @("sanity_checks.py"))
$ok = $ok -and (Invoke-Step "Known-answer verification suite (27)" @("verify_all.py"))
$ok = $ok -and (Invoke-Step "Smoke test" @("evaluate.py", "--config", "../configs/smoke_revision.json", "--domain", "time",
                                            "--models", "nn100_narrow_s42=../runs/neural100k_seed42/best.pt",
                                            "--out", "../results/revision3/smoke.csv"))
if (-not $ok) { Write-Host "A check or the setup failed: nothing else was run. Send the output above to Claude."; Stop-Transcript | Out-Null; exit 1 }

$Matched = @()
foreach ($s in $Seeds) {
    $Matched += "nn100_narrow_s$s=../runs/neural100k_seed$s/best.pt"
    $Matched += "nn100_wide_s$s=../runs/neural100k_wide_ds_seed$s/best.pt"
    if ($s -eq 42) { $Matched += "hy_narrow_s42=../runs/hybrid_100k/best.pt"; $Matched += "hy_wide_s42=../runs/hybrid_wide_ds/best.pt" }
    else { $Matched += "hy_narrow_s$s=../runs/hybrid_seed$s/best.pt"; $Matched += "hy_wide_s$s=../runs/hybrid_wide_ds_seed$s/best.pt" }
}
$Len = @("nn50_narrow_s42=../runs/neural/best.pt", "nn50_wide_s42=../runs/neural_wide_ds/best.pt")
foreach ($s in 1, 2, 3) { $Len += "nn50_narrow_s$s=../runs/neural_seed$s/best.pt"; $Len += "nn50_wide_s$s=../runs/neural_wide_ds_seed$s/best.pt" }
$One = @("nn1d_onedmrs_s42=../runs/neural_1dmrs/best.pt", "hy1d_onedmrs_s42=../runs/hybrid_1dmrs/best.pt")
foreach ($s in 1, 2, 3) { $One += "nn1d_onedmrs_s$s=../runs/neural_1dmrs_seed$s/best.pt"; $One += "hy1d_onedmrs_s$s=../runs/hybrid_1dmrs_seed$s/best.pt" }
$Two = @("nn100_narrow_s42=../runs/neural100k_seed42/best.pt", "hy_narrow_s42=../runs/hybrid_100k/best.pt")

# A. known-answer test
Invoke-Block "oracle"       "../configs/eval_rev3_oracle.json"       @("oracle_tdlC_100ns", "oracle_tdlC_1500ns", "oracle_tdlC_2000ns", "oracle_tdlC_60mps") "time" @()
Invoke-Block "oracle_1dmrs" "../configs/eval_rev3_oracle_1dmrs.json" @("oracle_onedmrs_3mps", "oracle_onedmrs_30mps") "time" @()

# B. estimation error diagnostics
New-Item -ItemType Directory -Force -Path "../results/revision3/diag" | Out-Null
foreach ($d in @(@("eval_rev3_oracle_1dmrs.json", "oracle_onedmrs_30mps"), @("eval_rev3_oracle.json", "oracle_tdlC_1500ns"),
                 @("eval_rev3_oracle.json", "oracle_tdlC_2000ns"), @("eval_rev3_oracle.json", "oracle_tdlC_60mps"))) {
    $out = "../results/revision3/diag/$($d[1]).csv"
    if (Test-Path "$out.done") { Write-Host "SKIP (done): diag $($d[1])"; continue }
    $ok = Invoke-Step "diag $($d[1])" @("diag_estimation.py", "--config", "../configs/$($d[0])", "--scenario", $d[1],
                                        "--domain", "time", "--batches", "20", "--out", $out)
    if ($ok) { New-Item -ItemType File -Force -Path "$out.done" | Out-Null }
}

# C. 60 m/s with and without the CFO stage
Invoke-Block "speed60" "../configs/eval_rev3_speed60.json" @("speed60_clean", "speed60_impaired") "time" $Two

# D. main re-evaluation with the corrected LMMSE (also the independent repeat)
Invoke-Block "tdlc"    "../configs/eval_rev3_tdlc.json" @("delay_tdlC_100ns", "delay_tdlC_300ns", "delay_tdlC_1000ns", "delay_tdlC_1500ns", "delay_tdlC_2000ns") "time" ($Matched + $Len)
Invoke-Block "tdlc_fd" "../configs/eval_rev3_tdlc.json" @("delay_tdlC_100ns", "delay_tdlC_300ns", "delay_tdlC_1000ns", "delay_tdlC_1500ns", "delay_tdlC_2000ns") "freq" @()
$null = Invoke-Step "Compare with revision run 1" @("compare_repeat.py", "--run1", "../results/revision/thresholds.csv",
                                                     "--run3", "../results/revision3/tdlc/summary_thresholds.csv",
                                                     "--out", "../results/revision3/repeat_check.csv")
Invoke-Block "onedmrs"  "../configs/eval_rev2_1dmrs.json"    @("onedmrs_tdlC_3mps", "onedmrs_tdlC_10mps", "onedmrs_tdlC_20mps", "onedmrs_tdlC_30mps", "onedmrs_tdlC_45mps", "onedmrs_tdlD_30mps") "time" $One
Invoke-Block "profiles" "../configs/eval_rev2_profiles.json" @("profile_tdlA_300ns", "profile_tdlA_1000ns", "profile_tdlA_2000ns",
                                                               "profile_tdlB_300ns", "profile_tdlB_1000ns", "profile_tdlB_2000ns",
                                                               "profile_tdlD_300ns", "profile_tdlD_1000ns", "profile_tdlD_2000ns") "time" $Matched
Invoke-Block "mobility" "../configs/eval_rev2_mobility.json" @("speed_tdlC_30mps", "speed_tdlC_45mps", "speed_tdlC_60mps") "time" $Matched
Invoke-Block "measured" "../configs/eval_rev2_measured.json" @("measured_clean", "measured_impaired") $null $Matched
Invoke-Block "los"      "../configs/eval_rev2_los.json"      @("los_tdlD_30mps_clean") "time" @()

Write-Host ""
Write-Host ("FINISHED in {0} minutes" -f [math]::Round(((Get-Date) - $started).TotalMinutes, 1))
$results | Format-Table -AutoSize
Write-Host "Log saved to: $log"
Stop-Transcript | Out-Null
