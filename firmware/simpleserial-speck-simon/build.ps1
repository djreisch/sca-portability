# Builds the firmware inside the (space-free) ChipWhisperer firmware tree, then copies the hex back.
# Usage: powershell -File build.ps1 [-Platform CWNANO|CW304] [-FCpu 7500000] [-Src <firmware dir>]
#   CWNANO : STM32F030 target of the ChipWhisperer-Nano (Arm GCC)
#   CW304  : ATmega328P ("NOTDUINO" layout), clocked from the Nano's 7.5 MHz clock output (avr-gcc
#            from the Arduino IDE install). F_CPU must match the clock actually fed to XTAL1, since the
#            UART baud divisor is derived from it.
# $env:SCA_TOOLCHAIN (default %LOCALAPPDATA%\sca-toolchain) must hold armgcc\ (Arm GNU toolchain) and chipwhisperer\
# (a clone of newaetech/chipwhisperer). The path must not contain spaces.
param([string]$Platform = "CWNANO", [string]$FCpu = "7500000", [string]$Src = "")
$ErrorActionPreference = "Stop"
$here = if ($Src) { (Resolve-Path $Src).Path } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$name = Split-Path -Leaf $here
$ext  = if ($env:SCA_TOOLCHAIN) { $env:SCA_TOOLCHAIN } else { Join-Path $env:LOCALAPPDATA "sca-toolchain" }
$fw   = Join-Path $ext "chipwhisperer\firmware\mcu\$name"
$avr  = Get-ChildItem "$env:LOCALAPPDATA\Arduino15\packages\arduino\tools\avr-gcc" -Directory |
        Sort-Object Name | Select-Object -Last 1
New-Item -ItemType Directory -Force $fw | Out-Null
Copy-Item "$here\*.c", "$here\*.h", "$here\makefile" $fw -Force -ErrorAction SilentlyContinue
$env:PATH = "$ext\armgcc\bin;$($avr.FullName)\bin;C:\msys64\usr\bin;C:\Windows\System32"
Push-Location $fw
$extra = @()
if ($Platform -eq "CW304") { $extra += "MCU=atmega328p" }   # CW304 defaults to atmega328 (non-P signature)
& C:\msys64\usr\bin\make.exe "PLATFORM=$Platform" "F_CPU=$FCpu" CRYPTO_TARGET=NONE SS_VER=SS_VER_1_1 OPT=s @extra
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { throw "make failed ($code)" }
Copy-Item "$fw\$name-$Platform.hex" $here -Force
Write-Output "Built $name-$Platform.hex"
