# ==============================================================================
#  ShakerMaker - Step 3: Build and Compile
#  Version : 2.0
# ==============================================================================
#  Initializes the compiler environment, builds ShakerMaker, creates
#  sitecustomize.py for DLL loading, and runs a smoke test.
#
#  IMPORTANT: This script must be run from CMD, not PowerShell, because
#  VsDevCmd.bat and setvars.bat modify the CMD environment. This script
#  launches a CMD subprocess automatically to handle this.
#
#  Run from RUN_ME.bat or manually:
#      PowerShell -ExecutionPolicy Bypass -File .\shakermaker_build.ps1
# ==============================================================================

param(
    [switch]$NonInteractive,
    [switch]$FFSPOnly
)

. "$PSScriptRoot\00_shakermaker_common.ps1"

# Wraps "Press Enter to exit" so it is skipped when called from Run All
function Wait-Enter { if (-not $NonInteractive) { Read-Host "  Press Enter to exit" } }

# --- Load config --------------------------------------------------------------
$cfg             = Read-ShakerConfig "$PSScriptRoot\shakermaker.cfg"
$PYTHON_VERSION      = $cfg["PYTHON_VERSION"]
$PYTHON_FULL_VERSION = $cfg["PYTHON_FULL_VERSION"]
$VENV_NAME           = $cfg["VENV_NAME"]
$VENV_BASE           = $cfg["VENV_BASE"]
$COMPILER_DIR        = $cfg["COMPILER_DIR"]
$VENV_PATH           = "$VENV_BASE\$VENV_NAME"
$JUNCTION_PATH       = "$COMPILER_DIR\ShakerMaker"
$LOG_FILE            = "$VENV_BASE\shakermaker_build.log"

$VS_DEV_CMD  = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat"
$SETVARS_BAT = "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
$IFX_EXE     = "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\ifx.exe"
$IFORT_BAT   = "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\ifort.bat"
$INTEL_LIB   = "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib"
$INTEL_MPI   = "C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin"
$INTEL_BIN   = "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin"
$SITE_PKG    = "$VENV_PATH\Lib\site-packages"

function Log { param([string]$m) Write-ShakerLog $LOG_FILE $m }

# --- Banner -------------------------------------------------------------------
Clear-Host
Write-Host ""
Write-Host "  +---------------------------------------------------------+" -ForegroundColor Cyan
Write-Host "  |      ShakerMaker - Step 3: Build and Compile            |" -ForegroundColor Cyan
Write-Host "  |      Python $PYTHON_FULL_VERSION  |  Venv: $VENV_NAME" -ForegroundColor Cyan
Write-Host "  +---------------------------------------------------------+" -ForegroundColor Cyan
Write-Host ""
Log "Build started - user: $env:USERNAME - Python: $PYTHON_FULL_VERSION"
# NOTE: Transcript starts AFTER the CMD build subprocess completes.
# Starting it here causes "The pipeline has been stopped" in PS 5.1
# when Start-Process cmd.exe writes output back to the console.

# ==============================================================================
Print-Header "STEP 1 - Pre-Build Checks"
# ==============================================================================

$abort = $false

# Junction
if (Test-Path "$JUNCTION_PATH\setup.py") {
    Print-OK "Junction found: $JUNCTION_PATH"
    Log "[OK] Junction OK"
} else {
    Print-FAIL "Junction not found or setup.py missing at $JUNCTION_PATH"
    Print-INFO "Run Step 2 (Junction Setup) first."
    Log "[!!] Junction missing"
    $abort = $true
}

# Venv
if (Test-Path "$VENV_PATH\Scripts\python.exe") {
    Print-OK "Virtual environment found: $VENV_PATH"
    Log "[OK] Venv OK"
} else {
    Print-FAIL "Virtual environment not found at $VENV_PATH"
    Print-INFO "Run Step 1 (Prerequisites Setup) first."
    Log "[!!] Venv missing"
    $abort = $true
}

# Visual Studio
if (Test-Path $VS_DEV_CMD) {
    Print-OK "Visual Studio 2022 found"
    Log "[OK] VS2022 OK"
} else {
    Print-FAIL "VsDevCmd.bat not found at $VS_DEV_CMD"
    Log "[!!] VS2022 missing"
    $abort = $true
}

# Intel ifx
if (Test-Path $IFX_EXE) {
    Print-OK "Intel ifx found"
    Log "[OK] ifx OK"
} else {
    Print-FAIL "ifx.exe not found at $IFX_EXE"
    Print-INFO "Run Step 1 and install Intel oneAPI HPC Toolkit."
    Log "[!!] ifx missing"
    $abort = $true
}

if ($abort) {
    Write-Host ""
    Print-FAIL "One or more required components are missing. Cannot proceed."
    Log "Build aborted - missing components"
    Wait-Enter
    exit 1
}

# Installed binaries must not be in use: Windows locks a loaded .pyd, so the
# install step fails half-way if a Jupyter kernel / Python session that
# imported shakermaker is still open.
$lockedPyd = @()
$pydFilter = if ($FFSPOnly) { "ffsp_core*.pyd" } else { "*.pyd" }
Get-ChildItem "$SITE_PKG\shakermaker" -Recurse -Filter $pydFilter -ErrorAction SilentlyContinue | ForEach-Object {
    try {
        $fs = [System.IO.File]::Open($_.FullName, 'Open', 'ReadWrite', 'None')
        $fs.Close()
    } catch {
        $lockedPyd += $_.FullName
    }
}
if ($lockedPyd.Count -gt 0) {
    Write-Host ""
    Print-FAIL "ShakerMaker is loaded by a running Python process - cannot overwrite:"
    foreach ($f in $lockedPyd) { Print-INFO $f }
    Print-INFO "Close the Jupyter kernels / Python sessions that imported shakermaker and run this step again."
    Log "[!!] Build aborted - installed .pyd locked: $($lockedPyd -join ', ')"
    Wait-Enter
    exit 1
}
Print-OK "Installed binaries are not in use"

# ==============================================================================
Print-Header "STEP 2 - Create ifort.bat Wrapper"
# ==============================================================================

# ifort.bat is needed because f2py looks for ifort but Intel 2025 only has ifx
if (Test-Path $IFORT_BAT) {
    Print-OK "ifort.bat wrapper already exists"
    Log "[OK] ifort.bat exists"
} else {
    try {
        "@ifx %*" | Set-Content $IFORT_BAT -Encoding ASCII
        Print-OK "ifort.bat wrapper created at $IFORT_BAT"
        Log "[OK] ifort.bat created"
    } catch {
        Print-FAIL "Failed to create ifort.bat - try running as Administrator"
        Print-INFO "Or manually run: echo @ifx %* > `"$IFORT_BAT`""
        Log "[!!] ifort.bat creation failed: $_"
        Wait-Enter
        exit 1
    }
}

# ==============================================================================
Print-Header "STEP 3 - Run Build via CMD"
# ==============================================================================

Write-Host ""
Write-Host "  The build requires a CMD environment with VS and Intel compilers." -ForegroundColor White
Write-Host "  Launching build subprocess now..." -ForegroundColor Gray
Write-Host ""
Log "Launching CMD build subprocess"

if ($FFSPOnly) {
    # FFSP development must not reinstall or overwrite the unrelated FK core.
    # Windows locks imported .pyd files, so a full setup.py install can fail
    # before the FFSP extension is reached even when the FFSP code is valid.
    $buildDirectory = "$JUNCTION_PATH\shakermaker\ffsp"
    $buildCommand = @"
set FC=ifx
python -m numpy.f2py -c ffsp.pyf ffsp_wrapper.f90 ffsp_comm.f90 spfield_n.f90 dcf_subs_1.f90 slip_rate.f90 ffsp_tool.f --backend meson -m ffsp_core 2>&1
"@
} else {
    $buildDirectory = $JUNCTION_PATH
    # setup.py builds both extensions with f2py's meson backend (ifx + MSVC) against the venv's
    # numpy; --no-build-isolation keeps that numpy instead of a fresh one from the internet.
    $buildCommand = "python -m pip install . --no-build-isolation 2>&1"
}

# Build the CMD script as a temp file
$buildCmdScript = "$env:TEMP\shakermaker_build_cmd.bat"

$cmdContent = @"
@echo off
chcp 65001 >nul
rem setvars.bat runs "call vars.bat" from the current folder; this variable would break it
set NoDefaultCurrentDirectoryInExePath=
rem skip the VsDevCmd telemetry launcher (slow, and leaves a background process)
set VSCMD_SKIP_SENDTELEMETRY=1

echo.
echo  Initializing Visual Studio environment...
call "$VS_DEV_CMD" -arch=x64 -host_arch=x64
if errorlevel 1 (
    echo  [!!] VsDevCmd.bat failed
    exit /b 1
)

echo  Initializing Intel oneAPI environment...
call "$SETVARS_BAT" intel64
if errorlevel 1 (
    echo  [!!] setvars.bat failed
    exit /b 1
)

echo  Activating virtual environment...
call "$VENV_PATH\Scripts\activate.bat"

echo  Setting Intel LIB path...
set LIB=%LIB%;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib
echo  Setting Intel PATH...
set PATH=%PATH%;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin

echo  Running build...
cd /d "$buildDirectory"
$buildCommand
if errorlevel 1 (
    echo  [!!] Build failed - will retry once using cache
    exit /b 2
)

echo  [OK] Build completed successfully
exit /b 0
"@

$cmdContent | Set-Content $buildCmdScript -Encoding ASCII
Log "CMD build script written to $buildCmdScript"

# Run the CMD script
$buildExit = Invoke-CmdScript $buildCmdScript

if ($buildExit -eq 0) {
    Print-OK "Build completed successfully"
    Log "[OK] Build subprocess exited 0"
} elseif ($buildExit -eq 2) {
    Print-INFO "First attempt failed - retrying once (read the error above if it fails again)"
    Log "[--] First build attempt failed - retrying with cache"

    # Wait up to 20s for numpy's CPU dispatch cache to be written to disk.
    # The first attempt generates the cache; the second attempt uses it.
    $cacheFile = "$JUNCTION_PATH\build\temp.win-amd64-cpython-310\Release\ccompiler_opt_cache_ext.py"
    $waited = 0
    while (-not (Test-Path $cacheFile) -and $waited -lt 20) {
        Start-Sleep -Seconds 1
        $waited++
    }
    if ($waited -gt 0) { Print-INFO "Waited ${waited}s for cache file before retrying" }

    $buildExit2 = Invoke-CmdScript $buildCmdScript

    if ($buildExit2 -eq 0) {
        Print-OK "Build completed successfully on second attempt"
        Log "[OK] Build succeeded on retry"
    } else {
        Print-FAIL "Build failed on retry (exit code $buildExit2)"
        Log "[!!] Build failed on retry"
        Wait-Enter
        exit 1
    }
} else {
    Print-FAIL "Build failed (exit code $buildExit)"
    Log "[!!] Build subprocess exited $buildExit"
    Wait-Enter
    exit 1
}

# Clean up temp file
Remove-Item $buildCmdScript -Force -ErrorAction SilentlyContinue

if ($FFSPOnly) {
    $compiledFFSP = Get-ChildItem "$buildDirectory\ffsp_core*.pyd" |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $compiledFFSP) {
        Print-FAIL "FFSP binary was not created"
        exit 1
    }
    Copy-Item $compiledFFSP.FullName "$SITE_PKG\shakermaker\ffsp\$($compiledFFSP.Name)" -Force
    Print-OK "FFSP binary copied to the virtual environment"
    Log "[OK] FFSP binary installed in the virtual environment"
}

# Start transcript NOW - all CMD subprocesses are done, safe to start
Start-Transcript -Path "$PSScriptRoot\shakermaker.log" -Append -Force | Out-Null

# ==============================================================================
Print-Header "STEP 4 - Create sitecustomize.py"
# ==============================================================================

# sitecustomize.py is auto-loaded by Python at every startup.
# It sets MPI environment variables and adds Intel DLL paths.
# Required in BOTH the venv site-packages AND the Python base site-packages
# so that Jupyter and VS Code find the DLLs regardless of how they launch.

$siteContent = Get-SiteCustomizeContent @($INTEL_BIN, $INTEL_MPI)

# Find Python base site-packages
$pythonExeBase = & "$VENV_PATH\Scripts\python.exe" -c "import sys; print(sys._base_executable)" 2>&1
$pythonBaseLib = Split-Path $pythonExeBase
$siteCustomizeBase = "$pythonBaseLib\Lib\site-packages\sitecustomize.py"
$siteCustomizeVenv = "$SITE_PKG\sitecustomize.py"

# Remove any stale sitecustomize.py before writing new ones
if (Test-Path $siteCustomizeVenv) {
    Remove-Item $siteCustomizeVenv -Force
    Print-INFO "Removed stale sitecustomize.py from venv"
    Log "[--] Removed stale $siteCustomizeVenv"
}
if (Test-Path $siteCustomizeBase) {
    Remove-Item $siteCustomizeBase -Force
    Print-INFO "Removed stale sitecustomize.py from Python base"
    Log "[--] Removed stale $siteCustomizeBase"
}

# Write to venv site-packages
try {
    [System.IO.File]::WriteAllText($siteCustomizeVenv, $siteContent)
    Print-OK "sitecustomize.py created in venv: $siteCustomizeVenv"
    Log "[OK] sitecustomize.py venv created"
} catch {
    Print-FAIL "Failed to create sitecustomize.py in venv: $_"
    Log "[!!] sitecustomize.py venv failed: $_"
}

# Write to Python base site-packages
try {
    [System.IO.File]::WriteAllText($siteCustomizeBase, $siteContent)
    Print-OK "sitecustomize.py created in Python base: $siteCustomizeBase"
    Log "[OK] sitecustomize.py base created"
} catch {
    Print-FAIL "Failed to create sitecustomize.py in Python base: $_"
    Log "[!!] sitecustomize.py base failed: $_"
}

# Verify venv
$written = Get-Content $siteCustomizeVenv -Raw
if ($written -match "I_MPI_FABRICS") {
    Print-OK "sitecustomize.py contents verified"
} else {
    Print-FAIL "sitecustomize.py contents look wrong - check manually"
    Log "[!!] sitecustomize.py verification failed"
}


# ==============================================================================
Print-Header "STEP 4b - Add Intel paths to user PATH"
# ==============================================================================

# User scope is sufficient for terminals and avoids requiring administrator
# privileges merely to compile or run ShakerMaker.

$pathsToAdd = @(
    "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
    "C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin"
)

$userPath = [Environment]::GetEnvironmentVariable("PATH", "User")

foreach ($p in $pathsToAdd) {
    if ($userPath -notlike "*$p*") {
        $userPath = "$userPath;$p"
        Print-INFO "Adding to user PATH: $p"
        Log "[--] Adding to PATH: $p"
    } else {
        Print-OK "Already in user PATH: $p"
        Log "[OK] Already in PATH: $p"
    }
}

try {
    [Environment]::SetEnvironmentVariable("PATH", $userPath, "User")
    Print-OK "User PATH updated - Intel MPI and DLLs are available to this user"
    Log "[OK] User PATH updated"
} catch {
    Print-FAIL "Failed to update user PATH: $_"
    Log "[!!] User PATH update failed: $_"
}

# ==============================================================================
Print-Header "STEP 5 - Smoke Test"
# ==============================================================================

# Smoke test must run inside a CMD with VS + Intel + venv initialized.
# Running from PowerShell directly causes MPI to crash on init.

$smokeScript = "$env:TEMP\shakermaker_smoke.bat"

$smokeContent = @"
@echo off
chcp 65001 >nul
set NoDefaultCurrentDirectoryInExePath=
set VSCMD_SKIP_SENDTELEMETRY=1
call "$VS_DEV_CMD" -arch=x64 -host_arch=x64 >nul 2>&1
call "$SETVARS_BAT" intel64 >nul 2>&1
call "$VENV_PATH\Scripts\activate.bat" >nul 2>&1
set LIB=%LIB%;$INTEL_LIB
set PATH=%PATH%;$INTEL_BIN
python -c "from shakermaker import core; from shakermaker.ffsp import ffsp_core; print('core OK'); print('ffsp_core OK')"
if errorlevel 1 (
    echo [!!] core import failed
    exit /b 1
)
exit /b 0
"@

$smokeContent | Set-Content $smokeScript -Encoding ASCII
Write-Host "  Testing core import inside initialized CMD..." -ForegroundColor White

$smokeExit = Invoke-CmdScript $smokeScript

if ($smokeExit -eq 0) {
    Print-OK "core import OK"
    Log "[OK] smoke test passed"
} else {
    Print-FAIL "core import failed - check DLL paths or MPI installation"
    Log "[!!] smoke test failed"
}
Remove-Item $smokeScript -Force -ErrorAction SilentlyContinue



# ==============================================================================
$line = "=" * 70
Write-Host ""
Write-Host $line -ForegroundColor Cyan
Write-Host "  Build complete!" -ForegroundColor Green
Write-Host "  Venv    : $VENV_PATH" -ForegroundColor White
Write-Host "  Build   : $JUNCTION_PATH" -ForegroundColor White
Write-Host "  Log     : $LOG_FILE" -ForegroundColor White
Write-Host ""
Write-Host "  To activate your environment:" -ForegroundColor White
Write-Host "  $VENV_PATH\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host $line -ForegroundColor Cyan
Write-Host ""
Log "Build script complete"
Stop-Transcript | Out-Null
Wait-Enter
