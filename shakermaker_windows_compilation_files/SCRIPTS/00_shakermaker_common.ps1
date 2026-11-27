# ==============================================================================
#  ShakerMaker - Shared Config Reader
#  This file is dot-sourced by all scripts:
#      . "$PSScriptRoot\shakermaker_common.ps1"
# ==============================================================================

function Read-ShakerConfig {
    param([string]$ConfigPath)

    if (-not (Test-Path $ConfigPath)) {
        Write-Host "  [!!]  Config file not found: $ConfigPath" -ForegroundColor Red
        Write-Host "        Please make sure shakermaker.cfg is in the same folder as the scripts." -ForegroundColor Gray
        Read-Host "  Press Enter to exit"
        exit 1
    }

    $cfg = @{}

    # The tracked template first, then the optional shakermaker.local.cfg
    # (ignored by git) on top of it, so personal values override the template.
    $localPath = Join-Path (Split-Path $ConfigPath -Parent) "shakermaker.local.cfg"
    $files = @($ConfigPath)
    if (Test-Path $localPath) { $files += $localPath }

    foreach ($file in $files) {
        Get-Content $file | ForEach-Object {
            $line = $_.Trim()
            # Skip empty lines and comments
            if ($line -eq "" -or $line.StartsWith("#")) { return }
            if ($line -match "^([^=]+)=(.*)$") {
                $key   = $matches[1].Trim()
                $value = $matches[2].Trim()
                # Skip lines where value is empty (e.g. commented-out SHAKERMAKER_SOURCE)
                if ($value -ne "") {
                    # Expand %USERNAME%
                    $value = $value -replace "%USERNAME%", $env:USERNAME
                    $cfg[$key] = $value
                }
            }
        }
    }

    # --- Validate required keys -----------------------------------------------
    $required = @("PYTHON_VERSION", "PYTHON_FULL_VERSION", "VENV_NAME", "VENV_BASE", "COMPILER_DIR", "PYTHON_DEPS")
    foreach ($key in $required) {
        if (-not $cfg.ContainsKey($key)) {
            Write-Host "  [!!]  Missing required config key: $key" -ForegroundColor Red
            Write-Host "        Please check shakermaker.cfg" -ForegroundColor Gray
            Read-Host "  Press Enter to exit"
            exit 1
        }
    }

    return $cfg
}

function Write-ShakerLog {
    param([string]$LogFile, [string]$msg)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts  $msg" | Tee-Object -FilePath $LogFile -Append | Out-Null
}

# Runs a .bat file in cmd.exe on the current console and returns its exit code.
#
# Do NOT replace this with "Start-Process -Wait": in Windows PowerShell 5.1 that
# waits for the whole process tree, and the MSVC compiler leaves a telemetry
# daemon (vctip.exe, sometimes mspdbsrv.exe) running for minutes after cl/link
# finish. The first build of a session therefore looked "hung" after compiling
# and only a second run (daemon already alive, not a child any more) returned.
# WaitForExit() waits only for cmd.exe itself.
function Invoke-CmdScript {
    param([string]$ScriptPath)
    $proc = Start-Process -FilePath "cmd.exe" -ArgumentList "/d /c `"$ScriptPath`"" `
        -NoNewWindow -PassThru
    $null = $proc.Handle      # cache the handle so ExitCode stays readable
    $proc.WaitForExit()
    return $proc.ExitCode
}

# Content of sitecustomize.py. The isdir guards matter: os.add_dll_directory
# raises on a missing folder, which would break EVERY Python start-up if
# oneAPI is moved, updated or not installed yet.
function Get-SiteCustomizeContent {
    param([string[]]$DllDirs)
    $list = ($DllDirs | ForEach-Object { "    r`"$_`"," }) -join "`r`n"
    return @"
import os
os.environ["I_MPI_FABRICS"] = "shm"
os.environ["FI_PROVIDER"] = "sockets"
for _d in (
$list
):
    if os.path.isdir(_d):
        os.add_dll_directory(_d)
"@
}

# Root of the repository these scripts live in (...\ShakerMaker), or "" if the
# scripts were copied somewhere else.
function Get-RepoRootFromScripts {
    param([string]$ScriptRoot)
    try {
        $root = (Resolve-Path (Join-Path $ScriptRoot "..\..") -ErrorAction Stop).Path
        if (Test-Path (Join-Path $root "setup.py")) { return $root }
    } catch {}
    return ""
}

function Print-Header {
    param([string]$title)
    $line = "=" * 70
    Write-Host ""
    Write-Host $line -ForegroundColor Cyan
    Write-Host "  $title" -ForegroundColor Cyan
    Write-Host $line -ForegroundColor Cyan
}

function Print-OK   { param([string]$msg) Write-Host "  [OK]  $msg" -ForegroundColor Green  }
function Print-SKIP { param([string]$msg) Write-Host "  [--]  $msg" -ForegroundColor Yellow }
function Print-FAIL { param([string]$msg) Write-Host "  [!!]  $msg" -ForegroundColor Red    }
function Print-INFO { param([string]$msg) Write-Host "        $msg" -ForegroundColor Gray   }
