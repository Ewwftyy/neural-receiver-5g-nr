# run_revision4.ps1 - revision run 4 (see results/revision4/PLAN.md). About 17-19 h.
# Re-run the same command to resume: finished training runs and evaluation blocks are skipped.
# Starts with 13 sanity checks, 27 + 7 known-answer tests (about 5 min); a single failure stops the run.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_revision4.ps1

$Py = "D:\Research\venvs\nrx\Scripts\python.exe"
$NewSeeds = @(4, 5, 6, 7, 8, 9)
$Narrow = @(42, 1, 2, 3, 4, 5, 6, 7, 8, 9)
$Wide = @(42, 1, 2, 3)
$EvalSeeds = @("888", "999")
$Blocks = "10240"
$NeuralArgs = @("--model", "neural", "--width", "64", "--dilations", "1,2,3,2,1,1", "--steps", "100000")
$Windows = [ordered]@{
    "delay_tdlC_100ns"    = @(1.5, 4.0)
    "delay_tdlC_300ns"    = @(2.0, 4.5)
    "delay_tdlC_1500ns"   = @(3.5, 9.0)
    "delay_tdlC_2000ns"   = @(3.5, 12.5)
    "profile_tdlA_1000ns" = @(2.5, 11.0)
    "profile_tdlB_1000ns" = @(2.5, 9.0)
}

function Get-Grid($lo, $hi) {
    $g = @(); $e = $lo
    $inv = [System.Globalization.CultureInfo]::InvariantCulture
    while ($e -le $hi + 1e-9) { $g += $e.ToString("0.0", $inv); $e += 0.5 }
    return $g
}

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
New-Item -ItemType Directory -Force -Path "results\revision4\precision", "results\revision4\isi" | Out-Null
$log = Join-Path $PSScriptRoot "results\revision4\run_log_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
Start-Transcript -Path $log | Out-Null
powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location -Path (Join-Path $PSScriptRoot "scripts")
$results = @()
$started = Get-Date

# ---------------------------------------------------------------- 0. checks (all must pass)
$ok = Invoke-Step "Write configs" @("make_revision4_configs.py")
$ok = $ok -and (Invoke-Step "Sanity checks (13)" @("sanity_checks.py"))
$ok = $ok -and (Invoke-Step "Known-answer verification suite (27)" @("verify_all.py"))
$ok = $ok -and (Invoke-Step "Run-4 known-answer tests (7)" @("verify_rev4.py"))
if (-not $ok) { Write-Host "A check failed: nothing else was run. Send the output above to Claude."; Stop-Transcript | Out-Null; exit 1 }

# ---------------------------------------------------------------- 1. train six more narrow seeds
foreach ($s in $NewSeeds) {
    $dir = "../runs/neural100k_seed$s"
    $label = "Train neural 100k narrow seed $s"
    if (Test-TrainDone $dir 100000) { Write-Host "SKIP (done): $label"; continue }
    $null = Invoke-Step $label (@("train.py", "--config", "../configs/base.json") + $NeuralArgs + @("--seed", "$s", "--out", $dir))
}
$missing = @($Narrow | Where-Object { -not (Test-TrainDone "../runs/neural100k_seed$_" 100000) })
if ($missing.Count -gt 0) { Write-Host "Training incomplete for seeds $missing. Re-run this script."; Stop-Transcript | Out-Null; exit 1 }

$Models = @()
foreach ($s in $Narrow) { $Models += "nn100_narrow_s$s=../runs/neural100k_seed$s/best.pt" }
foreach ($s in $Wide)   { $Models += "nn100_wide_s$s=../runs/neural100k_wide_ds_seed$s/best.pt" }

# ---------------------------------------------------------------- 2. large in-range validation set
$vb = "../results/revision4/val_bmd.csv"
if (-not (Test-Path "$vb.done")) {
    if (Invoke-Step "Validation score on 16k slots" (@("val_bmd.py", "--out", $vb, "--models") + $Models)) {
        New-Item -ItemType File -Force -Path "$vb.done" | Out-Null }
} else { Write-Host "SKIP (done): validation score" }

# ---------------------------------------------------------------- 3. perfect-CSI test
foreach ($sc in @("oracle_tdlC_100ns", "oracle_tdlC_1500ns", "oracle_tdlC_2000ns")) {
    $out = "../results/revision4/isi/$sc.csv"
    if (Test-Path "$out.done") { Write-Host "SKIP (done): isi $sc"; continue }
    $a = @("evaluate.py", "--config", "../configs/eval_rev4_isi.json", "--scenario", $sc, "--domain", "time",
           "--seed", "888", "--fixed-blocks", $Blocks, "--ebno") + (Get-Grid 1.5 5.5) +
         @("--out", $out, "--save-blocks", "../results/revision4/isi/$sc.npz")
    if (Invoke-Step "isi $sc" $a) { New-Item -ItemType File -Force -Path "$out.done" | Out-Null }
}

# ---------------------------------------------------------------- 4. precision block
foreach ($es in $EvalSeeds) {
    foreach ($sc in $Windows.Keys) {
        $base = "../results/revision4/precision/${sc}_e$es"
        if (Test-Path "$base.csv.done") { Write-Host "SKIP (done): precision $sc seed $es"; continue }
        $w = $Windows[$sc]
        $a = @("evaluate.py", "--config", "../configs/eval_rev4_precision.json", "--scenario", $sc, "--domain", "time",
               "--seed", $es, "--fixed-blocks", $Blocks, "--ebno") + (Get-Grid $w[0] $w[1]) +
             @("--out", "$base.csv", "--save-blocks", "$base.npz", "--models") + $Models
        if (Invoke-Step "precision $sc seed $es" $a) { New-Item -ItemType File -Force -Path "$base.csv.done" | Out-Null }
    }
}

# ---------------------------------------------------------------- 5. apply the rules
$null = Invoke-Step "Apply PLAN.md rules" @("analyze_rev4.py", "--dir", "../results/revision4")

Write-Host ""
Write-Host ("=" * 70)
$results | Format-Table -AutoSize | Out-Host
Write-Host ("Total time: {0:N1} h" -f ((Get-Date) - $started).TotalHours)
Stop-Transcript | Out-Null
