# ShakerMaker — Windows Compilation Files
```         
                                                           ▄█████▀ 

 ▄█          ▄████████ ████████▄     ▄████████ ███    █▄  ███▄▄▄▄    ▄██████▄  
███         ███    ███ ███   ▀███   ███    ███ ███    ███ ███▀▀▀██▄ ███    ███ 
███         ███    ███ ███    ███   ███    ███ ███    ███ ███   ███ ███    ███ 
███         ███    ███ ███    ███  ▄███▄▄▄▄██▀ ███    ███ ███   ███ ███    ███ 
███       ▀███████████ ███    ███ ▀▀███▀▀▀▀▀   ███    ███ ███   ███ ███    ███ 
███         ███    ███ ███    ███ ▀███████████ ███    ███ ███   ███ ███    ███ 
███▌    ▄   ███    ███ ███   ▄███   ███    ███ ███    ███ ███   ███ ███    ███ 
█████▄▄██   ███    █▀  ████████▀    ███    ███ ████████▀   ▀█   █▀   ▀██████▀  
▀                                   ███    ███                                 
      ▄█    █▄     ▄████████  ███     ███    ▄████████    ▄████████ 
     ███    ███   ███         ███     ███   ███          ███    ███ 
     ███    ███   ███         ███     ███   ███          ███    ███ 
    ▄███▄▄▄▄███  ▄███▄▄▄▄     ███     ███  ▄███▄▄▄▄     ▄███▄▄▄▄██▀
   ▀▀███▀▀▀▀███  ▀███▀▀▀▀      ███   ███   ▀███▀▀▀▀    ▀▀███▀▀▀▀▀ 
            ███   ███           ███ ███     ███        ▀███████████
            ███   ███            █████      ███          ███    ███
            ███   ███            █████      ███          ███    ███
            █▀     ▀████████      ███        ▀████████   ███    ███
```
This repository contains the automated scripts to compile and install **ShakerMaker 1.0** on Windows 11 using Python 3.10, Intel oneAPI compilers, and Visual Studio 2022.

---

## Requirements

Before running anything, make sure your machine has internet access and enough disk space. The full installation requires approximately 20 GB for Visual Studio 2022 and the Intel oneAPI toolkits.

| Tool | Version | Purpose |
|------|---------|---------|
| Windows 11 | Any | Operating system |
| Python | 3.10.x | Runtime and build environment |
| Git | 2.x | Repository access |
| Visual Studio 2022 Community | 17.x | C++ compiler (`cl.exe`) |
| Intel oneAPI Base Toolkit | 2025.x | Math Kernel Library (MKL) |
| Intel oneAPI HPC Toolkit | 2025.x | Fortran compiler (`ifx`) and Intel MPI |
| NumPy | 2.2.6 | Build and runtime; the same pins as `requirements-dev.txt` (with meson and ninja, which build the Fortran extensions) |

---

## Repository Structure

```
shakermaker_windows_compilation_files/
└── SCRIPTS/
    ├── shakermaker.cfg               ← Central configuration file (edit this first)
    ├── 00_shakermaker_common.ps1     ← Shared functions used by all scripts (do not edit)
    ├── 01_shakermaker_setup.ps1      ← Step 1: Install prerequisites and create virtual environment
    ├── 02_shakermaker_junction.ps1   ← Step 2: Create junction to the ShakerMaker repository
    ├── 03_shakermaker_build.ps1      ← Step 3: Compile ShakerMaker and configure DLL loading
    └── RUN_ME.bat                    ← Main launcher with interactive menu
```

---

## Quick Start

### Step 1 — Edit the configuration file

Open `SCRIPTS\shakermaker.cfg` and fill in your settings. This is the only file you need to edit.

```ini
# Python version
PYTHON_VERSION      = 3.10
PYTHON_FULL_VERSION = 3.10.9

# Name of the virtual environment to create
# Keep this SHORT to avoid Windows command-line length errors during compilation
VENV_NAME           = shakermaker_venv

# Base folder for the virtual environment
# Result will be: C:\Users\your_username\shakermaker_venv
VENV_BASE           = C:\Users\%USERNAME%

# Folder where the junction will be created (must have no spaces)
COMPILER_DIR        = C:\shakermaker_compiler

# Full path to your ShakerMaker source repository
# This path may contain spaces — the junction script handles it
# OPTIONAL - when omitted, the repository that contains these scripts is used
# SHAKERMAKER_SOURCE  = C:\path\to\your\ShakerMaker

# Python packages to install in the virtual environment
# Add any additional packages you need here
PYTHON_DEPS = numpy==2.2.6 scipy==1.15.3 h5py==3.16.0 numba==0.67.0 mpi4py==4.1.2 meson==1.12.1 ninja==1.13.2 setuptools==80.9.0 wheel psutil pytest pandas matplotlib
```

> **Important:** Keep `VENV_NAME` short (e.g. `sm_venv`, `shaker`). Long names cause Windows command-line length errors during compilation.

---

### Step 2 — Open PowerShell as Administrator and run the scripts

All scripts must be run from a **PowerShell window opened as Administrator**. This is required because Step 3 adds Intel MPI to the Windows system PATH permanently — without Administrator rights, `mpiexec` will not work and you will only be able to run sequential simulations.

1. Press `Win + X` and select **Windows PowerShell (Admin)** or **Terminal (Admin)**
2. Navigate to the `shakermaker_windows_compilation_files` folder:
   ```powershell
   cd "C:\path\to\shakermaker_windows_compilation_files"
   ```
3. Unblock the scripts (only needed the first time, or after downloading updates):
   ```powershell
   Get-ChildItem SCRIPTS | Unblock-File
   ```
4. Launch the menu:
   ```powershell
   .\SCRIPTS\RUN_ME.bat
   ```

You will see an interactive menu:

```
+==========================================================+
|             ShakerMaker - Windows Setup Menu             | 
+==========================================================+
|                                                          |
|   [1]  Step 1 - Install Prerequisites                   |
|         (Python, Git, VS2022, Intel oneAPI, venv, deps) |
|                                                          |
|   [2]  Step 2 - Create Junction                         |
|         (link your repo to a space-free build path)     |
|                                                          |
|   [3]  Step 3 - Build and Compile                       |
|         (compile ShakerMaker + smoke test)              |
|                                                          |
|   [4]  Run All Steps in Order (1 then 2 then 3)         |
|                                                          |
|   [Q]  Quit                                             |
|                                                          |
+==========================================================+
```

For a fresh installation on a new machine, choose **[4] Run All Steps in Order**. All confirmation prompts accept **Enter** as Yes.

---

## What Each Script Does

### `shakermaker.cfg` — Central Configuration

The single source of truth for all scripts. All paths, version numbers, virtual environment names, and Python dependencies are defined here. No other file needs to be edited.

Personal values (for example `SHAKERMAKER_SOURCE`) can go in an optional `SCRIPTS\shakermaker.local.cfg`, which is ignored by git and overrides the template. The junction script writes the validated source path there, so the tracked `shakermaker.cfg` stays unmodified.

---

### `00_shakermaker_common.ps1` — Shared Functions

Loaded automatically by the other three scripts via dot-sourcing. Contains shared helper functions for reading the config, writing logs, and printing colored output. Do not run this file directly.

---

### `01_shakermaker_setup.ps1` — Prerequisites and Virtual Environment

**What it does:**

- **STEP 0** — Cleans any stale `sitecustomize.py` files left by previous installations that could cause DLL errors at startup
- **STEP 1** — Checks whether each required tool is already installed: Git, Python 3.10, Visual Studio 2022, Intel oneAPI Base and HPC Toolkits. Shows `[OK]` for installed tools and `[--]` for missing ones
- **STEP 2** — Checks whether the virtual environment already exists. If it does, reuses it. If not, marks it for creation
- **STEP 3** — Checks which Python packages from `PYTHON_DEPS` are already installed at the correct version. Missing or wrong-version packages are marked for installation
- **STEP 4** — Shows a full summary of everything that will be installed and asks for confirmation (Enter = Yes)
- **STEP 5** — Installs only the missing system components via `winget`
- **STEP 6** — Upgrades `pip` inside the virtual environment
- **STEP 7** — Installs missing Python packages from `PYTHON_DEPS`
- **STEP 8** — Writes a clean `sitecustomize.py` to the Python base so Intel DLLs and MPI environment variables are configured at every Python startup
- **STEP 9** — Final verification of all installed packages

> **Note:** Visual Studio and Intel oneAPI are large downloads (5–10 GB each). The script waits for each installer to finish before proceeding.

---

### `02_shakermaker_junction.ps1` — Junction Setup

**Why this is needed:**

The ShakerMaker source repository may live inside a path with spaces (for example inside Dropbox or OneDrive). Windows compiler tools cannot handle spaces in paths and will fail. The solution is to create a Windows junction — a filesystem link — from a clean path with no spaces to the actual repository location.

**What it does:**

- **STEP 1** — Locates the source: `SHAKERMAKER_SOURCE` from `shakermaker.cfg` if it points to a valid repo, otherwise the repository these scripts live in. Only asks for a path when neither works
- **STEP 2** — Checks the junction at `COMPILER_DIR\ShakerMaker`. If it already points to the source nothing is done; if it points elsewhere it is replaced
- **STEP 3** — Creates the `COMPILER_DIR` folder if it does not exist, then creates the junction using `mklink /J`
- **STEP 4** — Saves the source path to `shakermaker.local.cfg` (ignored by git) only when it was typed by hand
- **STEP 5** — Verifies the junction is a valid reparse point and that `setup.py` is reachable through it

**Result:** `C:\shakermaker_compiler\ShakerMaker\` → your actual repository

---

### `03_shakermaker_build.ps1` — Build and Compile

**What it does:**

- **STEP 1** — Pre-build checks: verifies junction, virtual environment, Visual Studio, and Intel `ifx` compiler are all present, and that the installed `.pyd` files are not locked by a running Python/Jupyter session
- **STEP 2** — Creates the `ifort.bat` wrapper (`ifort` → `ifx`). It was needed by the old `numpy.distutils` build; the meson build calls `ifx` directly (`setup.py` sets `FC=ifx`), so the wrapper is now only kept for older checkouts
- **STEP 3** — Launches a CMD subprocess with the full build environment initialized (VsDevCmd + setvars + venv + Intel paths) and runs `python -m pip install . --no-build-isolation`: `setup.py` builds `shakermaker.core` and `shakermaker.ffsp.ffsp_core` with f2py's meson backend (`ifx` for Fortran, `cl.exe` for C) against the venv's numpy. A failed attempt is retried once
- **STEP 4** — Cleans any stale `sitecustomize.py` files and writes a fresh one to both the venv and the Python base site-packages. This file sets Intel MPI environment variables (`I_MPI_FABRICS`, `FI_PROVIDER`) and DLL paths so ShakerMaker can be imported from Jupyter, VS Code, or any launcher without manual setup
- **STEP 4b** — Adds Intel compiler and MPI paths to the Windows system PATH permanently. This allows `mpiexec` to be called from any CMD window without running `setvars.bat` first. **Requires Administrator rights**
- **STEP 5** — Smoke test: runs `from shakermaker import core` inside an initialized CMD to verify the build succeeded

**Why CMD and not PowerShell for the build:**

`VsDevCmd.bat` and `setvars.bat` modify PATH and environment variables of the calling shell. This only works correctly in CMD. The script launches a temporary `.bat` file as a subprocess to handle this.

> **Note on first-time compilation:** two causes used to make the first build of a session fail or hang. (1) `WinError 206`: the old `numpy.distutils` build repeated the whole `INCLUDE` path on the `cl.exe` command line until it exceeded the Windows limit; the meson build does not use `numpy.distutils`. (2) The script appeared frozen after compiling because `Start-Process -Wait` also waits for `vctip.exe`, a telemetry process the MSVC compiler leaves running; the scripts now wait only for the build itself.

---

## After Installation

Once the build completes, ShakerMaker is ready to use.

### Using in Jupyter or VS Code

Select the virtual environment as your Python kernel. The imports work directly:

```python
from shakermaker import shakermaker
from shakermaker.crustmodel import CrustModel
from shakermaker.pointsource import PointSource
from shakermaker.stationlist import StationList
import numpy as np
import matplotlib.pyplot as plt
```

### Running parallel simulations with MPI

Open a **fresh CMD** window, activate your virtual environment, and run:

```cmd
C:\Users\your_username\shakermaker_venv\Scripts\activate.bat
cd "C:\path\to\your\model"
mpiexec -n 10 python your_script.py
```

After Step 3, `mpiexec` is available from any CMD window without needing `setvars.bat` or `VsDevCmd.bat`.

**From Git Bash** (e.g. `tools/dev/accept.sh`), Intel MPI's `mpiexec` also needs `I_MPI_ROOT`, which `setvars.bat` sets.
Start Git Bash from a CMD where `setvars.bat` ran, or set it in Git Bash before `mpiexec`:

```bash
export I_MPI_ROOT="/c/Program Files (x86)/Intel/oneAPI/mpi/latest"
```

### A development copy built in place (tests, a branch clone)

`python setup.py build_ext --inplace` builds the extensions inside the clone but does not install it, so scripts run
outside the clone (`python tests\engine\mpi_engine_contract.py`, `mpiexec ... python script.py`) cannot import
`shakermaker`. Put the clone first on the venv's path with a `.pth` file (or use `pip install -e . --no-build-isolation`):

```cmd
python -c "import site; print(site.getsitepackages()[-1])"
echo C:\path\to\the\clone> <that folder>\00_dev.pth
```

`import shakermaker` adds the Intel runtime folder (`%ONEAPI_ROOT%\compiler\latest\bin`, by default
`C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin`) to the DLL search path.

**Known limit (2.2.0):** in a bare environment (no `setvars.bat`, that folder not on `PATH`) `import shakermaker.core`
still fails now and then with `DLL load failed`, even with that call. Until this is understood, keep the oneAPI
compiler `bin` folder on `PATH` (Step 3 adds it to the system PATH) or run `setvars.bat` first.

---

## Log File

All three scripts append to a single transcript log at:

```
SCRIPTS\shakermaker.log
```

If you encounter any issue, send this file for support.

---

## Troubleshooting

### Scripts are blocked and cannot run

Open PowerShell as Administrator, navigate to `shakermaker_windows_compilation_files` and run:

```powershell
Get-ChildItem SCRIPTS | Unblock-File
```

### `mpiexec` is not recognized

Step 3 was not run as Administrator so the Intel MPI path was not added to the system PATH. Open PowerShell as Administrator and run Step 3 again.

### Build fails with `WinError 206: The filename or extension is too long`

This should no longer happen (see the note in the build section). If it does, check that `setup.py` is up to date, delete the `build` folder of the repository and run Step 3 again.

### Build stops with "ShakerMaker is loaded by a running Python process"

Windows cannot overwrite a `.pyd` that is in use. Close the Jupyter kernels and Python sessions that imported `shakermaker`, then run Step 3 again.

### `DLL load failed while importing core`

Put the oneAPI compiler `bin` folder on `PATH` (Step 3 adds it to the system PATH) or run `setvars.bat` in that
window: `import shakermaker` also adds the folder to the DLL search path, but in a bare environment that alone is not
reliable yet (known limit). If oneAPI is installed elsewhere, set `ONEAPI_ROOT` to its folder. Run Step 3 again to
recreate `sitecustomize.py`.

### `setup.py: 'ifx' not found on PATH` (or `'meson'`, `'ninja'`, `numpy ... found`)

`setup.py` checks the toolchain before building and names what is missing. `ifx`: run the build from the CMD that Step 3 prepares (VsDevCmd + setvars). `meson`, `ninja` or a wrong numpy: install the pins of `PYTHON_DEPS` (Step 1).

### `ImportError: shakermaker.core was built with numpy X, the running numpy is Y`

The `.pyd` was compiled in another environment. Run Step 3 again in the venv that runs ShakerMaker.

### `The input line is too long` in CMD

The PATH overflowed from running `VsDevCmd.bat` or `setvars.bat` multiple times in the same window. Close it and open a fresh one.

### `FileNotFoundError: barry_allen\Scripts` or similar stale venv error

A `sitecustomize.py` from a previous installation is still active. Run Step 1 — STEP 0 cleans all stale files automatically.

---

## Reinstalling ShakerMaker

Run Step 3 again. It recompiles, reinstalls, and recreates `sitecustomize.py` automatically.

---

## Tested Configuration

| Component | Version |
|-----------|---------|
| Windows | 11 (26200.x) |
| Python | 3.10.11 |
| Visual Studio 2022 Community | 17.14.28 |
| Intel oneAPI Base Toolkit | 2025.x |
| Intel oneAPI HPC Toolkit | 2025.x |
| NumPy | 1.26.4 with the `numpy.distutils` build; 2.2.6 with the f2py meson build (`ifx` + `cl.exe`), validated on Windows |
| ShakerMaker | 1.0 (branch: optimize_process) |