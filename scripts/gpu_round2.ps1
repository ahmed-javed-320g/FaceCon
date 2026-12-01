# GPU rounds 2 and 3 (PREREGISTRATION.md A10, A11, A9 replication, A18). Run from the project root:
#
#     powershell -ExecutionPolicy Bypass -File scripts\gpu_round2.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\gpu_round2.ps1 -Steps k150,pair
#
# Every step writes a NEW file under gpu\ and a log under logs_round2\. A step whose output
# already exists is skipped, so nothing committed is overwritten and a rerun resumes where
# it stopped. A non-zero exit from any of the three drivers means a pre-registered check FAILED: that is
# a result, not a crash, and the script carries on. At the end everything to bring back is
# zipped into round2_results.zip.
param([string[]]$Steps = @("k150", "pair", "transfer", "transfer_hidden", "split85", "transfer_maf", "transfer_hidden_maf", "transfer_abs", "transfer_hidden_abs"))

$ErrorActionPreference = "Continue"
# with -File, "a,b" arrives as one string: split it into step names
$Steps = @($Steps | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$env:PYTHONUNBUFFERED = "1"
$root = (Get-Location).Path

if (-not (Test-Path "gpu\controls.py")) { Write-Host "Run this from the FaceCon project root (the folder with gpu\ and config\)."; exit 2 }
if (-not (Test-Path "outputs\kg_geno\genotypes_1kg.npz")) { Write-Host "Missing outputs\kg_geno\genotypes_1kg.npz: these steps need the 1000 Genomes file."; exit 2 }
if (-not (Test-Path "gpu\pair_screen.py")) { Write-Host "gpu\pair_screen.py missing: extract the update zip over this folder first."; exit 2 }

New-Item -ItemType Directory -Force -Path logs_round2 | Out-Null

$plan = [ordered]@{
  "k150"            = @{ out = "gpu\controls_kg_na_mix_c150.json";     args = @("-m", "gpu.controls", "--config", "config/kg_na_mix_c150.yaml", "--out", "gpu/controls_kg_na_mix_c150.json") }
  "pair"            = @{ out = "gpu\pair_screen_kg_mix.json";           args = @("-m", "gpu.pair_screen", "--config", "config/kg_na_mix.yaml", "--out", "gpu/pair_screen_kg_mix.json") }
  "transfer"        = @{ out = "gpu\ancestry_transfer_kg.json";         args = @("-m", "gpu.ancestry_transfer", "--config", "config/kg.yaml", "--out", "gpu/ancestry_transfer_kg.json") }
  "transfer_hidden" = @{ out = "gpu\ancestry_transfer_kg_hidden.json";  args = @("-m", "gpu.ancestry_transfer", "--config", "config/kg.yaml", "--hide-causal", "--out", "gpu/ancestry_transfer_kg_hidden.json") }
  "split85"         = @{ out = "gpu\controls_kg_na_mix_split85.json";  args = @("-m", "gpu.controls", "--config", "config/kg_na_mix_split85.yaml", "--out", "gpu/controls_kg_na_mix_split85.json") }
  "transfer_maf"        = @{ out = "gpu\ancestry_transfer_kg_maf01.json";        args = @("-m", "gpu.ancestry_transfer", "--config", "config/kg.yaml", "--min-train-maf", "0.01", "--out", "gpu/ancestry_transfer_kg_maf01.json") }
  "transfer_hidden_maf" = @{ out = "gpu\ancestry_transfer_kg_hidden_maf01.json"; args = @("-m", "gpu.ancestry_transfer", "--config", "config/kg.yaml", "--hide-causal", "--min-train-maf", "0.01", "--out", "gpu/ancestry_transfer_kg_hidden_maf01.json") }
  "transfer_abs"        = @{ out = "gpu\ancestry_transfer_kg_abs.json";        args = @("-m", "gpu.ancestry_transfer", "--config", "config/kg.yaml", "--min-train-maf", "0.01", "--out", "gpu/ancestry_transfer_kg_abs.json") }
  "transfer_hidden_abs" = @{ out = "gpu\ancestry_transfer_kg_hidden_abs.json"; args = @("-m", "gpu.ancestry_transfer", "--config", "config/kg.yaml", "--hide-causal", "--min-train-maf", "0.01", "--out", "gpu/ancestry_transfer_kg_hidden_abs.json") }
}

Write-Host "Preflight: the new tests"
python -m pytest -q tests/test_pair_screen.py tests/test_ancestry_transfer.py 2>&1 | Tee-Object -FilePath logs_round2\preflight.log
if ($LASTEXITCODE -ne 0) { Write-Host "Preflight failed; see logs_round2\preflight.log. Stopping."; exit 2 }

$summary = @()
foreach ($name in $Steps) {
  if (-not $plan.Contains($name)) { Write-Host "Unknown step '$name' (choose from: $($plan.Keys -join ', '))"; continue }
  $s = $plan[$name]
  if (Test-Path $s.out) { Write-Host "[$name] $($s.out) exists, skipped"; $summary += "$name : skipped (output exists)"; continue }
  $log = "logs_round2\$name.log"
  $t0 = Get-Date
  Write-Host "[$name] started $($t0.ToString('HH:mm'))  log: $log"
  & python @($s.args) 2>&1 | Tee-Object -FilePath $log
  $code = $LASTEXITCODE
  $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
  if (Test-Path $s.out) { $state = if ($code -eq 0) { "done, all required checks pass" } else { "done, a required check FAILED (exit $code) - this is a result" } }
  else { $state = "CRASHED (exit $code), no output - send logs_round2\$name.log" }
  Write-Host "[$name] $state  ($mins min)"
  $summary += "$name : $state ($mins min)"
}

$summary | Set-Content logs_round2\summary.txt
Write-Host "`n==== SUMMARY ===="; $summary | ForEach-Object { Write-Host $_ }

$bring = @($plan.Values | ForEach-Object { $_.out } | Where-Object { Test-Path $_ }) + @("logs_round2")
$zipname = "results_" + (Get-Date -Format "yyyyMMdd_HHmm") + ".zip"
Compress-Archive -Path $bring -DestinationPath $zipname
Write-Host "`nBring back: $root\$zipname"
