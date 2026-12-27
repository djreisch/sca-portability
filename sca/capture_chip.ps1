# Phase-match one ATmega328P in the Nano's breadboard socket, then capture 10k random-key profiling + 10k
# fixed-key attack traces for SPECK and SIMON (data/{speck,simon}_avr<N>_{profile,attack}.npz).
#   .\capture_chip.ps1 -Chip 4 -Group E     # external-clock fuses (E0/D9/FF): matched to chip 1's profiling set
#   .\capture_chip.ps1 -Chip 9 -Group S     # stock Uno fuses (also matched to chip 1, see below)
# Threshold 0.995: a different chip tops out below the 0.997 used for chip 1 vs itself (chip #4: best 0.996,
# gain 1.03 over 80 draws; good draws cluster at 0.994-0.996, the next phase bin sits near 0.98).
# Stock-fuse chips (-Group S) top out lower against chip 1 (chip #9: 0.991 with gain ~1 over 80 draws; its one 0.995
# draw had gain 0.84; a fixed 0.990 missed by 0.0004), so they use the adaptive match: -Thresh 0 -Tries 120
# (survey 30 draws, accept within 0.002 of the best gain-passing draw; see phase_match.py).
# Logs go to studies/speck-simon/results/logs/avr<N>_{phase,capture}_log.txt. Stops if the phase match fails.
param([Parameter(Mandatory)][int]$Chip, [Parameter(Mandatory)][ValidateSet("E", "S")][string]$Group,
      [double]$Thresh = 0.995, [int]$Tries = 80, [double]$MinGain = 0.95, [int]$N = 10000)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = if ($env:SCA_PYTHON) { $env:SCA_PYTHON } else { "python" }      # interpreter with chipwhisperer installed
$logs = "..\studies\speck-simon\results\logs"; New-Item -ItemType Directory -Force $logs | Out-Null
# Both groups are matched to chip 1: stock-fuse chip #9 resembles chip 1 (corr 0.99) far more than the Uno chip
# #3 (0.957), so #3, not the stock fuses, is the outlier. Group is kept only as a label.
$ref = "..\data\speck_avr_profile.npz"
$tag = "avr$Chip"
$plog = "$logs\${tag}_phase_log.txt"; $clog = "$logs\${tag}_capture_log.txt"

& $py phase_match.py $ref $Thresh $Tries $MinGain *> $plog
if (-not (Select-String -Path $plog -Pattern "^MATCHED" -Quiet)) {
    Write-Output "chip #${Chip}: no phase match (see $plog); not capturing"; exit 1
}
(Select-String -Path $plog -Pattern "^try").Line | Select-Object -Last 1

$base = 100 + 10 * $Chip          # seeds: speck profile/attack = base+1/+2, simon = base+3/+4
"" | Out-File $clog
foreach ($c in @(@("speck", 1), @("simon", 3))) {
    $cipher, $off = $c
    & $py capture.py --device avr --cipher $cipher --mode profile --n $N --samples 1000 --seed ($base + $off) `
        --out "..\data\${cipher}_${tag}_profile.npz" *>> $clog
    & $py capture.py --device avr --cipher $cipher --mode attack --n $N --samples 1000 --seed ($base + $off + 1) `
        --out "..\data\${cipher}_${tag}_attack.npz" *>> $clog
}
(Select-String -Path $clog -Pattern "^captured|^saved").Line
