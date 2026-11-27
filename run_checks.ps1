# run_checks.ps1 - the three integrity checks to run before writing study 2 up.
#
#     cd D:\Research\NRX\nrx_project
#     powershell -ExecutionPolicy Bypass -File .\run_checks.ps1
#
# 1. Claim 2's explanation in the submitted WCL paper. The paper attributes the
#    learned receivers' advantage at 1500-2000 ns to the pilot comb being unable
#    to follow the channel across frequency. That does not survive arithmetic:
#    the comb samples every 60 kHz and the coherence bandwidth at 2000 ns is
#    about 500 kHz, so it oversamples the ripples roughly eightfold. A cyclic-
#    prefix overflow story does not survive either, because OFDMChannel applies
#    the channel per subcarrier and never models inter-symbol interference.
#    check_selectivity.py measures what is actually left: resolvable taps grow
#    with delay spread while the pilot count is fixed, so pilot-only estimation
#    runs out of observations per degree of freedom. That is a limit on any
#    linear pilot-only estimator including the genie, and it is the limit a
#    receiver reading the data-bearing REs can get past.
#
# 2. The -1.47 dB adapted result at 2000 ns against the wide-trained -0.90 dB.
#    The difference is about twice the measurement variance paper 1 reports at
#    this delay spread, so repeat it on an independent set of channels (--seed)
#    before the claim goes anywhere near an abstract.
#
# 3. Both re-summarised so the numbers can be diffed against the originals.

# ---------------------------------------------------------------- settings
$Py      = "D:\Research\venvs\nrx\Scripts\python.exe"
$Adapted = "../runs/adapt_neural/adapted_crc.pt"

$Steps = @(

    @{ Label = "Claim 2: estimation degrees of freedom vs delay spread"; Exe = $Py; Args = @(
        "check_selectivity.py", "--config", "../configs/eval_extreme.json",
        "--out", "../results/selectivity.csv",
        "--figure", "../figures/selectivity.png") },

    @{ Label = "Repeat the extreme sweep, adapted model, independent seed"; Exe = $Py; Args = @(
        "evaluate.py", "--config", "../configs/eval_extreme.json", "--neural", $Adapted,
        "--seed", "20261010",
        "--out", "../results/eval_extreme_adapted_rep.csv") },

    @{ Label = "Summarize the repeat"; Exe = $Py; Args = @(
        "summarize_results.py", "--csv", "../results/eval_extreme_adapted_rep.csv",
        "--out", "../results/extreme_adapted_rep_summary.csv") }
)

# ---------------------------------------------------------------- runner
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $PSScriptRoot "results\run_log_checks_$stamp.txt"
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
