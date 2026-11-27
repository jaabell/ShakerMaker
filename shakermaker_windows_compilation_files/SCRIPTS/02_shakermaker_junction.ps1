# ==============================================================================
#  ShakerMaker - Step 2: Junction Setup
#  Version : 2.0
# ==============================================================================
#  Creates a space-free junction at C:\shakermaker_compiler\ShakerMaker
#  pointing to your actual repository (which may have spaces in its path).
#
#  Run from RUN_ME.bat or manually:
#      PowerShell -ExecutionPolicy Bypass -File .\shakermaker_junction.ps1
# ==============================================================================

param([switch]$NonInteractive)

. "$PSScriptRoot\00_shakermaker_common.ps1"

# Wraps "Press Enter to exit" so it is skipped when called from Run All
function Wait-Enter { if (-not $NonInteractive) { Read-Host "  Press Enter to exit" } }

# --- Load config --------------------------------------------------------------
$cfg             = Read-ShakerConfig "$PSScriptRoot\shakermaker.cfg"
$COMPILER_DIR    = $cfg["COMPILER_DIR"]
$JUNCTION_PATH   = "$COMPILER_DIR\ShakerMaker"
$LOG_FILE        = "C:\Users\$env:USERNAME\shakermaker_junction.log"

# SHAKERMAKER_SOURCE is optional in cfg (may be commented out)
$SOURCE_FROM_CFG = if ($cfg.ContainsKey("SHAKERMAKER_SOURCE")) { $cfg["SHAKERMAKER_SOURCE"] } else { "" }

function Log { param([string]$m) Write-ShakerLog $LOG_FILE $m }

# --- Banner -------------------------------------------------------------------
Clear-Host
Write-Host ""
Write-Host "  +---------------------------------------------------------+" -ForegroundColor Cyan
Write-Host "  |      ShakerMaker - Step 2: Junction Setup               |" -ForegroundColor Cyan
Write-Host "  |      User: $env:USERNAME" -ForegroundColor Cyan
Write-Host "  +---------------------------------------------------------+" -ForegroundColor Cyan
Write-Host ""
Log "Junction setup started - user: $env:USERNAME"
Start-Transcript -Path "$PSScriptRoot\shakermaker.log" -Append -Force | Out-Null

# ==============================================================================
Print-Header "STEP 1 - ShakerMaker Source Location"
# ==============================================================================

function Test-ShakerRepo { param([string]$p) return ($p -ne "" -and (Test-Path "$p\setup.py")) }

# Order of preference:
#   1. SHAKERMAKER_SOURCE from shakermaker.cfg, when it points to a real repo
#   2. the repository these scripts live in (no configuration needed)
#   3. ask the user (interactive mode only)
$REPO_FROM_SCRIPTS = Get-RepoRootFromScripts $PSScriptRoot
$sourcePath   = ""
$sourceOrigin = ""

if (Test-ShakerRepo $SOURCE_FROM_CFG) {
    $sourcePath   = $SOURCE_FROM_CFG
    $sourceOrigin = "shakermaker.cfg"
} else {
    if ($SOURCE_FROM_CFG -ne "") {
        Print-SKIP "SHAKERMAKER_SOURCE in shakermaker.cfg is not a ShakerMaker repo - ignoring it:"
        Print-INFO $SOURCE_FROM_CFG
        Log "[--] cfg source invalid: $SOURCE_FROM_CFG"
    }
    if ($REPO_FROM_SCRIPTS -ne "") {
        $sourcePath   = $REPO_FROM_SCRIPTS
        $sourceOrigin = "location of these scripts"
    }
}

if ($sourcePath -ne "") {
    Print-OK "Source ($sourceOrigin): $sourcePath"
    Log "[OK] Source ($sourceOrigin): $sourcePath"
    if (-not $NonInteractive) {
        $useIt = Read-Host "  Use this path? (Y/N - Enter = Yes)"
        if ($useIt -ne "" -and $useIt -notmatch "^[Yy]$") { $sourcePath = "" }
    }
}

if ($sourcePath -eq "") {
    if ($NonInteractive) {
        Print-FAIL "Could not locate the ShakerMaker repository."
        Print-INFO "Set SHAKERMAKER_SOURCE in shakermaker.cfg and try again."
        Log "[!!] Source not found (non-interactive)"
        exit 1
    }

    Write-Host "  Enter the full path to your ShakerMaker repository." -ForegroundColor White
    Write-Host "  This folder must contain setup.py and the shakermaker/ subfolder." -ForegroundColor Gray
    Write-Host "  Example: C:\Users\you\My Projects\ShakerMaker" -ForegroundColor Gray
    Write-Host ""

    $attempts = 0
    while ($true) {
        $attempts++
        if ($attempts -gt 5) {
            Print-FAIL "Too many invalid attempts. Exiting."
            Log "Aborted - too many invalid path attempts"
            Wait-Enter
            exit 1
        }

        # NOTE: do not call this variable $input - that is a PowerShell automatic variable
        $typedPath = (Read-Host "  ShakerMaker source path").Trim().Trim('"')

        if ([string]::IsNullOrWhiteSpace($typedPath)) {
            Print-FAIL "Path cannot be empty. Try again."
            continue
        }
        if (-not (Test-Path $typedPath)) {
            Print-FAIL "Path does not exist: $typedPath"
            continue
        }
        if (-not (Test-Path "$typedPath\setup.py")) {
            Print-FAIL "setup.py not found in: $typedPath"
            Print-INFO "Make sure this is the root of the ShakerMaker repository."
            continue
        }

        $sourcePath   = $typedPath
        $sourceOrigin = "typed"
        break
    }
}

$sourcePath = (Resolve-Path $sourcePath).Path.TrimEnd('\')

# ==============================================================================
Print-Header "STEP 2 - Check Existing Junction"
# ==============================================================================

if (Test-Path $JUNCTION_PATH) {
    $item = Get-Item $JUNCTION_PATH -Force
    if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        Print-FAIL "$JUNCTION_PATH exists but is a real folder, not a junction."
        Print-INFO "Rename or delete it by hand, then run this step again."
        Log "[!!] $JUNCTION_PATH is a real directory"
        Wait-Enter
        exit 1
    }

    $existingTarget = ([string]($item.Target | Select-Object -First 1)).TrimEnd('\')
    if ($existingTarget -ieq $sourcePath) {
        Print-OK "Junction already points to the source. Nothing to do."
        Print-INFO "$JUNCTION_PATH => $existingTarget"
        Log "[OK] Junction already correct"
        Stop-Transcript | Out-Null
        Wait-Enter
        exit 0
    }

    Print-SKIP "Junction points somewhere else - replacing it"
    Print-INFO "old: $existingTarget"
    Print-INFO "new: $sourcePath"
    # rmdir removes only the link, never the contents of the target
    cmd /c "rmdir `"$JUNCTION_PATH`"" | Out-Null
    if (Test-Path $JUNCTION_PATH) {
        Print-FAIL "Could not remove the existing junction at $JUNCTION_PATH"
        Log "[!!] Could not remove old junction"
        Wait-Enter
        exit 1
    }
    Log "Existing junction removed (was $existingTarget)"
} else {
    Print-SKIP "No junction found at $JUNCTION_PATH - will create"
    Log "[--] No junction found"
}

# ==============================================================================
Print-Header "STEP 3 - Create Junction"
# ==============================================================================

# Create compiler dir if needed
if (-not (Test-Path $COMPILER_DIR)) {
    try {
        New-Item -ItemType Directory -Path $COMPILER_DIR -Force | Out-Null
        Print-OK "Created directory: $COMPILER_DIR"
        Log "[OK] Created $COMPILER_DIR"
    } catch {
        Print-FAIL "Failed to create $COMPILER_DIR : $_"
        Log "[!!] Failed to create $COMPILER_DIR"
        Wait-Enter
        exit 1
    }
} else {
    Print-OK "Directory already exists: $COMPILER_DIR"
    Log "[OK] $COMPILER_DIR already exists"
}

# Create junction
try {
    $result = cmd /c "mklink /J `"$JUNCTION_PATH`" `"$sourcePath`"" 2>&1
    if (Test-Path $JUNCTION_PATH) {
        Print-OK "Junction created successfully"
        Print-INFO "  $JUNCTION_PATH"
        Print-INFO "  => $sourcePath"
        Log "[OK] Junction created: $JUNCTION_PATH => $sourcePath"
    } else {
        Print-FAIL "Junction creation failed: $result"
        Log "[!!] Junction creation failed: $result"
        Wait-Enter
        exit 1
    }
} catch {
    Print-FAIL "Error creating junction: $_"
    Log "[!!] Exception creating junction: $_"
    Wait-Enter
    exit 1
}

# ==============================================================================
Print-Header "STEP 4 - Update Config File"
# ==============================================================================

# Only a path typed by hand needs to be remembered. The auto-detected repo is
# found again on every run. It is saved to shakermaker.local.cfg (ignored by git)
# so the tracked template shakermaker.cfg is never modified.
if ($sourceOrigin -eq "typed") {
    $cfgPath    = "$PSScriptRoot\shakermaker.local.cfg"
    $cfgContent = @()
    if (Test-Path $cfgPath) { $cfgContent = @(Get-Content $cfgPath) }
    $cfgContent = @($cfgContent | Where-Object { $_ -notmatch "^\s*#?\s*SHAKERMAKER_SOURCE\s*=" })
    $cfgContent += "SHAKERMAKER_SOURCE = $sourcePath"
    $cfgContent | Set-Content $cfgPath
    Print-OK "SHAKERMAKER_SOURCE saved to shakermaker.local.cfg"
    Log "[OK] Config updated with SHAKERMAKER_SOURCE = $sourcePath"
} else {
    Print-OK "shakermaker.cfg left unchanged"
}

# ==============================================================================
Print-Header "STEP 5 - Verify Junction"
# ==============================================================================

$verify = Get-Item $JUNCTION_PATH -Force -ErrorAction SilentlyContinue
if ($verify -and ($verify.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    Print-OK "Junction verified as reparse point"
    Print-OK "setup.py reachable at $JUNCTION_PATH\setup.py : $(Test-Path "$JUNCTION_PATH\setup.py")"
    Log "[OK] Junction verified"
} else {
    Print-FAIL "Junction verification failed"
    Log "[!!] Junction verification failed"
}

# ==============================================================================
$line = "=" * 70
Write-Host ""
Write-Host $line -ForegroundColor Cyan
Write-Host "  Junction setup complete!" -ForegroundColor Green
Write-Host "  Junction : $JUNCTION_PATH" -ForegroundColor White
Write-Host "  Source   : $sourcePath" -ForegroundColor White
Write-Host "  Log      : $LOG_FILE" -ForegroundColor White
Write-Host "  Next     : Run Step 3 - Build and Compile" -ForegroundColor Yellow
Write-Host $line -ForegroundColor Cyan
Write-Host ""
Log "Junction setup complete"
Stop-Transcript | Out-Null
Wait-Enter