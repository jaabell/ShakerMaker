# Installation & compilation

ShakerMaker is not a pure-Python package. Its heart is a **Fortran** engine, 
Lupei Zhu's FK code (the `shakermaker.core` extension) plus the FFSP
stochastic-rupture generator (`shakermaker.ffsp.ffsp_core`). Those two must be
**compiled for your platform and your exact Python version** before the Python
API will import. This page walks through that compilation on Linux and on
Windows, end to end, explaining *why* each step is there.

!!! info "What actually gets built"
    `setup.py` drives NumPy's `f2py` to wrap the Fortran sources into two
    importable extensions:

    - `shakermaker/core.*.so` (Linux) / `core.*.pyd` (Windows), the FK Green's-function kernel.
    - `shakermaker/ffsp/ffsp_core.*`, the FFSP finite-fault generator.

    The file suffix encodes the Python version (e.g. `core.cpython-310-x86_64-linux-gnu.so`),
    so a build for Python 3.10 will **not** load under 3.11. Match your
    interpreter.

---

## Linux (native: recommended)

Linux is the smoothest path: the GNU Fortran compiler `gfortran` is all you
need, and MPI comes from OpenMPI. The example below uses Arch/OMARCHY
(`pacman`); on Debian/Ubuntu substitute `apt` (`gfortran`, `libopenmpi-dev`,
`python3-venv`).

### 1. System dependencies

```bash
sudo pacman -S gcc-fortran openmpi make python-setuptools
```

`gcc-fortran` provides `gfortran` (compiles the FK and FFSP sources);
`openmpi` provides `mpirun` and the headers `mpi4py` links against; `make` is
used by the FFSP build step.

### 2. A clean virtual environment

```bash
python -m venv ~/shakermaker_env
source ~/shakermaker_env/bin/activate
```

Isolating the install matters because of the next point, the build is
**version-sensitive**.

### 3. Python dependencies

The tested stack is pinned in `requirements-dev.txt` at the repository root,
the same file on Linux, Windows and a cluster:

| Package | Version | Why this one |
|---|---|---|
| Python | 3.10 to 3.12 | 3.10 on every machine of the project; 3.12 is tested too |
| numpy | 2.2.6 | the last numpy with Python 3.10 wheels; builds **and** runs the extensions |
| scipy | 1.15.3 | the last scipy with Python 3.10 wheels |
| h5py, numba, mpi4py | 3.16.0, 0.67.0, 4.1.2 | tested with numpy 2.2.6 |
| meson, ninja | 1.12.1, 1.13.2 | f2py's meson backend builds both Fortran extensions |
| setuptools | 80.9.0 | drives `setup.py`; any version >= 64 works |

```bash
pip install -r requirements-dev.txt
```

`setup.py` declares `numpy>=2.0`, `scipy`, `h5py` and `numba` as requirements and
`mpi4py` (`mpi`), `psutil` (`perf`), `hdf5plugin` (`compression`) and `matplotlib` +
`pandas` (`plot`) as extras. `shakermaker.sl_extensions` imports `pandas`
unconditionally, so it is needed even for a minimal install.

!!! note "Why numpy 2, and not 1.x any more"
    Earlier versions of this guide asked for NumPy 1.x because `setup.py` used
    `numpy.distutils`, which is gone on Python >= 3.12. Both extensions are now
    built with f2py's meson backend, which works on every Python from 3.10 on,
    and the whole project (tests, the CuPy GPU backend) runs on numpy 2. An
    extension must be built against the numpy major version that runs it: a
    `core` built against numpy 1.x under numpy 2.x stops at import with
    `ImportError: shakermaker.core was built with numpy 1.26.4, the running numpy
    is 2.2.6; rebuild it in this environment ...`.

Optional: `psutil` (in the pins) lets Stage 2 size its write blocks and its
in-memory cache of Green's functions from the RAM actually available; without it
ShakerMaker assumes 2 GB and works the same, only with smaller buffers.

!!! info "Optional: compressed Green's-function databases (`run_inter`)"
    `ShakerMaker.run_inter(scheme='tensor')`'s default (`store='zfp20'`) and
    `store='zstd'` need the optional `hdf5plugin` package to read/write their
    compressed database: `pip install hdf5plugin`. Without it, `run_inter`
    raises a clear `ImportError` up front rather than hanging under MPI or
    failing obscurely later; pass `store='f32'` to avoid the dependency
    entirely. `run()` never needs it.

### 4. Build & install

From the repository root:

```bash
cd /path/to/ShakerMaker
pip install . --no-build-isolation
```

`--no-build-isolation` compiles against the numpy you just installed, so the
extensions match the numpy that runs them (without it pip builds against the
newest numpy it can fetch, which still works for numpy 2.x but is not the
tested combination).

For development you usually want the compiled extensions **in the source tree**
so you can edit Python and re-import without reinstalling:

```bash
python setup.py build_ext --inplace        # or: pip install -e . --no-build-isolation
```

The repository path may contain spaces (up to 3.0.0 the f2py call split it at every space and the build failed). The build runs in a fresh temporary directory outside the checkout, removed after a successful build, so a synced folder never sees `build/temp.*`; `--build-temp DIR` keeps a directory of your own.

Both commands build the two extensions, `shakermaker/core.*.so` and
`shakermaker/ffsp/ffsp_core.*.so`, the same way (f2py, meson backend, `-O3`,
OpenMP for the FK core). Before compiling, `setup.py` checks the toolchain and
stops with one line naming what is missing:

```text
setup.py: numpy 1.26.4 found, the build needs numpy >= 2.0 (f2py meson backend); run: pip install -r requirements-dev.txt
setup.py: 'meson' not found on PATH (needed to build the Fortran extensions); see docs/web/guides/installation.md
```

A failed build never removes the modules of a previous successful one.

### 5. The FFSP extension

`ffsp_core` is built by the same commands as `core` (it is no longer a separate
step). To rebuild it alone, from `shakermaker/ffsp/`:

```bash
cd shakermaker/ffsp
python -m numpy.f2py -c ffsp.pyf \
    ffsp_wrapper.f90 ffsp_comm.f90 spfield_n.f90 dcf_subs_1.f90 slip_rate.f90 ffsp_tool.f \
    --backend meson --f77flags="-std=legacy" --f90flags="-std=legacy" -m ffsp_core
```

With a Python from mise or uv (python-build-standalone), whose `python.pc`
has a wrong prefix, prefix the command with
`CPATH=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")`
(`setup.py` does this by itself).

You only need it if you use `FFSPSource`; the rest of ShakerMaker (FK
engine, DRM, SW4 export) does not depend on it.

### 6. Verify

```bash
python -c "import shakermaker; print('ShakerMaker OK')"
python -c "from shakermaker import core; print('FK core OK')"
```

If both print cleanly, the Fortran extensions loaded.

### 7. Run with MPI

```bash
mpirun -np 4 python -m tests.engine.mpi_run_inter_tensor     # from the repository root, ~40 s
```

One MPI rank per CPU core (the FK kernel is single-threaded within a rank, see
[`run_inter`](running.md#many-receivers-run_inter)).

### 8. Optional: GPU backend of `run_inter`

The frequency-domain Stage 2 of `run_inter` can run on an NVIDIA GPU through
[CuPy](https://cupy.dev) (`run_inter(..., stage2='freq', backend='gpu')`, see
[the run_inter guide](run_inter.md#stage-2-in-the-frequency-domain)). Nothing
else needs it: without CuPy the CPU path runs as before. The CuPy wheel must
match the CUDA version of the driver on the machine (`nvidia-smi` prints it):
`pip install cupy-cuda12x` for a CUDA 12 driver, `pip install cupy-cuda13x` for
CUDA 13 (`pip install ".[gpu]"` installs the CUDA 12 wheel). CuPy also needs
the cuFFT library of the same CUDA version (`pip install nvidia-cufft` for CUDA
13, `nvidia-cufft-cu12` for CUDA 12) when no CUDA toolkit is installed.

---

## Windows (Intel oneAPI + MSVC)

Windows is harder because there is no free, drop-in Fortran compiler that
`f2py` recognises out of the box. The supported toolchain is **Intel oneAPI's
`ifx`** for Fortran together with **MSVC** (`cl.exe`) for the C sources. Plan
for an hour the first time. The steps below are condensed from the full
internal build log; the order matters.

!!! warning "Read these first, they cause most failures"
    - **Paths with spaces are supported** by `setup.py`. The junction of step 1 is optional: use it
      only if another tool of your chain still fails on a path with spaces.
    - **Use CMD, not PowerShell, for build steps.** PowerShell quoting breaks
      the compiler invocations.
    - **Use the pinned NumPy 2.2.6 to build and to run** (`requirements-dev.txt`;
      the scripts' `PYTHON_DEPS` has the same pins). The build is f2py's meson
      backend with `ifx` and `cl.exe`, as on Linux.
    - **Don't install MSYS2/gfortran** alongside Intel, it contaminates PATH.

### Required tools

| Tool | Version | Provides |
|---|---|---|
| Visual Studio 2022 Community | 17.x | MSVC `cl.exe` (C workload) |
| Intel oneAPI Base Toolkit | 2025.x | MKL |
| Intel oneAPI HPC Toolkit | 2025.x | the `ifx` Fortran compiler |
| Python | 3.10.x | matches the `.pyd` suffix |
| NumPy, meson, ninja | 2.2.6, 1.12.1, 1.13.2 | the pins of `requirements-dev.txt`; numpy builds **and** runs the extensions |

### 1. Junction for a path with spaces (optional)

The build itself accepts spaces in the path. If you prefer a space-free path anyway, in an **Administrator CMD**:

```cmd
mkdir C:\shakermaker_compiler
mklink /J "C:\shakermaker_compiler\ShakerMaker" "C:\Users\you\My Projects\ShakerMaker"
```

The commands below then run from `C:\shakermaker_compiler\ShakerMaker` (from your own checkout if you skip the junction).

### 2. Environment + venv (fresh CMD every time)

```cmd
call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
call "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" intel64
C:\Users\you\shaker_env\Scripts\activate.bat
where cl & where ifx & python --version
```

Never re-run `VsDevCmd.bat`/`setvars.bat` twice in the same window, PATH
overflows and CMD dies with *"The input line is too long"*. Open a fresh
window instead.

### 3. Python packages

```cmd
pip install -r requirements-dev.txt
```

(The old `ifort.bat` shim is not needed any more: `setup.py` calls `ifx`
directly through meson, `FC=ifx`.)

### 4. Build

```cmd
set LIB=%LIB%;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib
cd C:\shakermaker_compiler\ShakerMaker
python -m pip install . --no-build-isolation
```

The manual `LIB` line prevents `LNK1104: cannot open file 'ifconsol.lib'`,
which appears when `setvars.bat` doesn't export the Intel library path. The
build compiles `core.*.pyd` and `ffsp_core.*.pyd` with f2py's meson backend
(`ifx` for Fortran, `cl.exe` for C), then installs the Python files; use
`python setup.py build_ext --inplace` for an in-place build.

### 5. Make the Intel DLLs findable at startup (`sitecustomize.py`)

The compiled `core.pyd` links Intel oneAPI DLLs (`libiomp5md.dll`, …). If
Python starts without oneAPI initialised (e.g. from Jupyter), the import fails
with *"DLL load failed while importing core"*. The permanent fix is a
`sitecustomize.py` in site-packages, Python runs it automatically on every
startup. Create it with **PowerShell** (CMD's `echo` injects characters that
break the parser):

```powershell
$content = @"
import os
os.add_dll_directory(r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin")
os.add_dll_directory(r"C:\Program Files (x86)\Intel\oneAPI\mpi\latest\bin")
"@
[System.IO.File]::WriteAllText("C:\Users\you\shaker_env\Lib\site-packages\sitecustomize.py", $content)
```

!!! note "Recreate it after every reinstall"
    `pip uninstall` deletes `sitecustomize.py`.
    Re-run the snippet above each time you rebuild.

!!! warning "Known limit (2.2.0): keep oneAPI on PATH"
    `import shakermaker` adds `%ONEAPI_ROOT%\compiler\latest\bin` to the DLL search path, but in a
    bare environment (no `setvars.bat`, the folder not on `PATH`) `import shakermaker.core` still
    fails now and then with *"DLL load failed"*, with `sitecustomize.py` or without it. Until
    this is understood, keep the oneAPI compiler `bin` folder on `PATH` or run `setvars.bat`
    first.

### 6. MPI needs `locking=False`

On Windows, several MPI ranks opening the same HDF5 database deadlock on file
locking. The build patches `shakermaker.py` so every
`h5py.File(h5_database_name, …)` call passes `locking=False`. Do **not** set
the environment variable `HDF5_USE_FILE_LOCKING=FALSE`, that one blocks Python
from starting under MPI.

### 7. Smoke test

```cmd
C:\Users\you\shaker_env\Scripts\activate.bat
python -c "import shakermaker; print('shakermaker OK')"
python -c "from shakermaker import core; print('core OK')"
```

### 8. Run with MPI

```cmd
call "...\VsDevCmd.bat" -arch=x64 -host_arch=x64
call "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" intel64
C:\Users\you\shaker_env\Scripts\activate.bat
chcp 65001
cd "C:\path\to\your\model"
mpiexec -n 10 python your_script.py
```

`chcp 65001` switches CMD to UTF-8 so ShakerMaker's banner renders. Always
`cd` into the model directory first, relative paths resolve from the working
directory.

From **Git Bash** (for example `tools/dev/accept.sh`), Intel MPI's `mpiexec`
also needs `I_MPI_ROOT`, which `setvars.bat` sets: start Git Bash from a CMD
where `setvars.bat` ran, or `export I_MPI_ROOT="/c/Program Files (x86)/Intel/oneAPI/mpi/latest"`.

---

## Troubleshooting (Windows)

| Symptom | Cause | Fix |
|---|---|---|
| `DLL load failed while importing core` | Intel runtime not on the DLL path | (re)create `sitecustomize.py` |
| `setup.py: 'ifx' not found on PATH` | oneAPI not initialised | run `setvars.bat` in this CMD (step 2) |
| `setup.py: 'meson' not found on PATH` | pins not installed | `pip install -r requirements-dev.txt` |
| `ImportError: shakermaker.core was built with numpy X, the running numpy is Y` | `.pyd` from another venv | rebuild in this venv (step 4) |
| `LNK1104: cannot open 'ifconsol.lib'` | Intel `LIB` not set | the `set LIB=…` line before building |
| `The input line is too long` | PATH overflow | open a fresh CMD window |
| `error #6404` in `haskell.f` | long Fortran lines | `/extend-source:132` (already in `setup.py`) |

---

## Which platform?

| | Linux | Windows |
|---|---|---|
| Compiler | `gfortran` (free, built-in) | Intel `ifx` + MSVC |
| Setup effort | minutes | ~1 hour, first time |
| MPI | OpenMPI, native | Intel MPI, needs `locking=False` |
| Recommended for | clusters, production runs | desktop development |

For large production runs, **build natively on Linux**, it is simpler and the
MPI scaling is cleaner. Windows is convenient for desktop exploration.

## Next

[Getting started](first_steps.md) · [Running a simulation](running.md) · [Development on Linux](development.md)
