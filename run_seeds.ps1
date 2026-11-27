# run_seeds.ps1 - repeat-seed training and evaluation for paper 1.
#
# Trains the narrow (30-300 ns) and wide (30-1000 ns) neural and hybrid receivers
# with seeds 1, 2, 3 (seed 42 already exists), then evaluates every seed on the
# same slots (evaluate.py --seed 12345) at 100, 1000, 1500 and 2000 ns.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_seeds.ps1
#
# Safe to stop and restart: finished training runs and finished evaluations are
# skipped. Total if run from scratch: ~24 h training + ~4 h evaluation on the
# RTX 4050, so split it over several nights by just re-running the script.

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$Seeds = @(1, 2, 3)
$NeuralArgs = @("--model", "neural", "--width", "64", "--dilations", "1,2,3,2,1,1", "--steps", "50000")
$HybridArgs = @("--model", "hybrid", "--steps", "100000")

# Existing seed-42 runs and their output folders.
$Ranges = @(
    @{ Tag = "narrow"; Config = "../configs/base.json";         Neural42 = "../runs/neural";         Hybrid42 = "../runs/hybrid_100k";    NeuralDir = "../runs/neural_seed";         HybridDir = "../runs/hybrid_seed" },
    @{ Tag = "wide";   Config = "../configs/base_wide_ds.json"; Neural42 = "../runs/neural_wide_ds"; Hybrid42 = "../runs/hybrid_wide_ds"; NeuralDir = "../runs/neural_wide_ds_seed"; HybridDir = "../runs/hybrid_wide_ds_seed" }
)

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
    & $Py $argList | Out-Host   # keep output on screen, out of the return value
    $ok = ($LASTEXITCODE -eq 0)
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $status = if ($ok) { "OK" } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host ("[{0}] {1}  {2}  ({3} min)" -f (Get-Date -Format "HH:mm:ss"), $status, $label, $mins)
    $script:results += [PSCustomObject]@{ Step = $label; Status = $status; Minutes = $mins }
    return $ok
}

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"   # show training progress live instead of in bursts
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results\seeds" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $PSScriptRoot "results\seeds\run_log_$stamp.txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$results = @()
$started = Get-Date

# ---------------------------------------------------------------- training
# Neural first (claims 2 and 3 depend on it most), then hybrid.
foreach ($kind in @("neural", "hybrid")) {
    foreach ($r in $Ranges) {
        foreach ($s in $Seeds) {
            if ($kind -eq "neural") { $dir = "$($r.NeuralDir)$s"; $extra = $NeuralArgs; $steps = 50000 }
            else                    { $dir = "$($r.HybridDir)$s"; $extra = $HybridArgs; $steps = 100000 }
            $label = "Train $kind $($r.Tag) seed $s"
            if (Test-TrainDone $dir $steps) { Write-Host "SKIP (done): $label"; continue }
            $null = Invoke-Step $label (@("train.py", "--config", $r.Config) + $extra + @("--seed", "$s", "--out", $dir))
        }
    }
}

# ---------------------------------------------------------------- evaluation
# Every seed of a range is evaluated on the identical slots (evaluate.py default --seed 12345).
foreach ($r in $Ranges) {
    foreach ($s in @(42) + $Seeds) {
        if ($s -eq 42) { $nd = $r.Neural42; $hd = $r.Hybrid42 } else { $nd = "$($r.NeuralDir)$s"; $hd = "$($r.HybridDir)$s" }
        $out = "../results/seeds/eval_$($r.Tag)_seed$s.csv"
        $marker = "$out.done"
        $label = "Evaluate $($r.Tag) seed $s"
        if (Test-Path $marker) { Write-Host "SKIP (done): $label"; continue }
        if (-not (Test-Path "$nd/best.pt") -or -not (Test-Path "$hd/best.pt")) { Write-Host "SKIP (models missing): $label"; continue }
        $ok = Invoke-Step $label @("evaluate.py", "--config", "../configs/eval_seeds.json",
                                   "--neural", "$nd/best.pt", "--hybrid", "$hd/best.pt", "--out", $out)
        if ($ok) { New-Item -ItemType File -Force -Path $marker | Out-Null }
    }
}

# ---------------------------------------------------------------- summary
$null = Invoke-Step "Summarize seeds" @("summarize_seeds.py", "--dir", "../results/seeds",
                                        "--out", "../results/seeds/seed_summary.csv", "--figdir", "../figures/seeds")

Write-Host ""
Write-Host ("FINISHED in {0} minutes" -f [math]::Round(((Get-Date) - $started).TotalMinutes, 1))
$results | Format-Table -AutoSize
Write-Host "Log saved to: $log"
Stop-Transcript | Out-Null
