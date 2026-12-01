# NOTE: the Fortran/C extensions are built with f2py via numpy.distutils,
# which was removed from Python's packaging tooling in Python 3.12. This
# setup.py therefore only works on Python 3.8-3.11; building on Python >= 3.12
# requires migrating to meson-python / scikit-build.
from setuptools import setup
from numpy.distutils.core import Extension, setup as np_setup
import os
import sys
import shutil
import subprocess

from setuptools.command.install import install as _install
from numpy.distutils.command.build_ext import build_ext as _build_ext

on_rtd = os.environ.get('READTHEDOCS') == 'True'

name    = "shakermaker"

# Single source of truth for the package version: shakermaker/version.py
_version_globals = {}
with open(os.path.join(os.path.dirname(__file__), "shakermaker", "version.py")) as _vf:
    exec(_vf.read(), _version_globals)
version = _version_globals["shakermaker_version"]

release = "0.01"
author  = "Jose A. Abell, Jorge Crempien D., and Matias Recabarren"

profile = False

srcdir = "shakermaker/core/"
ffiles = [
    "subgreen.f", "subgreen2.f", "subfocal.f", "subfk.f", "subtrav.f",
    "tau_p.f", "kernel.f", "prop.f", "source.f", "bessel.f", "haskell.f",
    "fft.c", "Complex.c",
]
srcs = [srcdir + "core.pyf"] + [srcdir + f for f in ffiles]

if on_rtd:
    ext_modules = []
else:
    if profile:
        ext1 = Extension(
            name='shakermaker.core',
            sources=srcs,
            extra_f77_compile_args=[
                "-ffixed-line-length-132", "-Wno-tabs",
                "-Wno-unused-dummy-argument", "-pg", "-fopenmp",
            ],
            extra_link_args=["-pg", "-fopenmp"],
        )
    else:
        # Windows change: Intel ifx compiler flags (via intelvem f2py backend)
        if sys.platform == 'win32':
            f77_args     = ["/Qopenmp", "/extend-source:132"]
            link_args    = ["/Qopenmp", "/F67108864"]
            compile_args = ["-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION"]
        else:
            f77_args     = [
                "-ffixed-line-length-132", "-Wno-tabs",
                "-Wno-unused-dummy-argument", "-fPIC", "-fopenmp",
            ]
            link_args    = ["-fopenmp"]
            compile_args = ["-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION"]

        ext1 = Extension(
            name='shakermaker.core',
            sources=srcs,
            extra_f77_compile_args=f77_args,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )

    ext_modules = [ext1]


# =============================================================================
# FFSP compilation support
# =============================================================================

def _f2py_backend_args():
    """f2py's ``-c`` compile mode only grew a ``--backend`` flag in NumPy
    1.26, when the legacy distutils backend started being phased out
    (NumPy 2.0 removes it outright, requiring ``--backend meson``). Earlier
    f2py versions don't recognise the flag at all -- it gets swallowed as a
    positional source argument instead, so passing it unconditionally
    breaks the build on NumPy < 1.26, which is what this project's own
    build currently requires (numpy.distutils for shakermaker.core; see
    docs/web/guides/installation.md). Only ask for meson when it's both
    available and necessary.
    """
    import numpy
    major, minor = (int(x) for x in numpy.__version__.split(".")[:2])
    if major >= 2:
        return ["--backend", "meson"]
    # NumPy 1.26 has both backends: meson when it is installed, distutils otherwise.
    if (major, minor) >= (1, 26) and _which_meson():
        return ["--backend", "meson"]
    return []


def _which_meson():
    """meson on PATH or next to the running interpreter (a venv called by its full path)."""
    return shutil.which("meson") or shutil.which("meson", path=os.path.dirname(sys.executable))


def compile_ffsp():
    """Compile the FFSP Fortran wrapper using f2py."""
    ffsp_dir = os.path.join(os.path.dirname(__file__), 'shakermaker', 'ffsp')
    if sys.platform == 'win32':
        _compile_ffsp_windows(ffsp_dir)
    else:
        _compile_ffsp_linux(ffsp_dir)


def _compile_ffsp_linux(ffsp_dir):
    """Compile FFSP on Linux / macOS using gfortran via f2py."""
    fortran_sources = [
        "ffsp_wrapper.f90", "ffsp_comm.f90", "spfield_n.f90",
        "dcf_subs_1.f90", "slip_rate.f90", "ffsp_tool.f",
    ]
    # Only this platform's binary: the Windows .pyd can share the folder (synced checkouts).
    for f in os.listdir(ffsp_dir):
        if f.startswith('ffsp_core') and f.endswith('.so'):
            os.remove(os.path.join(ffsp_dir, f))

    cmd = [
        sys.executable, "-m", "numpy.f2py",
        "-c", "ffsp.pyf",
        *fortran_sources,
        *_f2py_backend_args(),
        "--f90flags=-O3 -fPIC",
        "--f77flags=-O3 -std=legacy -fPIC",
        "-m", "ffsp_core",
    ]
    # The meson backend ignores --f77flags; without -std=legacy recent gfortran (>= 10) rejects
    # the argument type mismatches of ffsp_tool.f. FFLAGS reaches every Fortran source.
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    if _f2py_backend_args():
        env["FFLAGS"] = (env.get("FFLAGS", "") + " -O3 -fPIC -std=legacy").strip()
    print("[ffsp] compiling on Linux/macOS...")
    result = subprocess.run(cmd, cwd=ffsp_dir, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        out = result.stdout + result.stderr
        print("\n".join(l for l in out.splitlines() if "Error" in l or "FAILED" in l))
        print(out[-3000:])
        raise RuntimeError("[ffsp] compilation failed -- see output above")

    so_files = [f for f in os.listdir(ffsp_dir)
                if f.startswith('ffsp_core') and f.endswith('.so')]
    if so_files:
        print(f"[OK] FFSP compiled (Linux): {so_files[0]}")
    else:
        raise RuntimeError("FFSP .so not found after compilation")


def _compile_ffsp_windows(ffsp_dir):
    """Compile FFSP on Windows using Intel ifx via f2py intelvem backend.

    capture_output=False so ifx compiler errors print directly to console.
    """
    fortran_sources = [
        "ffsp_wrapper.f90", "ffsp_comm.f90", "spfield_n.f90",
        "dcf_subs_1.f90", "slip_rate.f90", "ffsp_tool.f",
    ]
    # Only this platform's binary: the Linux .so can share the folder (synced checkouts).
    for f in os.listdir(ffsp_dir):
        if f.startswith('ffsp_core') and f.endswith('.pyd'):
            os.remove(os.path.join(ffsp_dir, f))

    cmd = [
        sys.executable, "-m", "numpy.f2py",
        "-c", "ffsp.pyf",
        *fortran_sources,
        "--fcompiler=intelvem",
        "--f90flags=/Qopenmp",
        "--f77flags=/Qopenmp",
        "-m", "ffsp_core",
    ]
    result = subprocess.run(cmd, cwd=ffsp_dir, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"[ffsp] f2py/ifx failed (exit {result.returncode}) "
            "-- read the ifx error lines above this message.")

    pyd_files = [f for f in os.listdir(ffsp_dir)
                 if f.startswith('ffsp_core') and f.endswith('.pyd')]
    if pyd_files:
        print(f"[OK] FFSP compiled (Windows): {pyd_files[0]}")
    else:
        raise RuntimeError(
            "FFSP .pyd not found after compilation despite returncode=0")


def _install_ffsp_binary(ffsp_dir):
    """Copy compiled .so/.pyd into site-packages after install."""
    import site
    ext = ".pyd" if sys.platform == "win32" else ".so"
    for sp in site.getsitepackages():
        dest = os.path.join(sp, "shakermaker", "ffsp")
        if os.path.isdir(dest):
            for f in os.listdir(ffsp_dir):
                if f.startswith("ffsp_core") and f.endswith(ext):
                    shutil.copy2(os.path.join(ffsp_dir, f),
                                 os.path.join(dest, f))
                    print(f"[ffsp] installed {f} -> {dest}")
            return


class PostInstallCommand(_install):
    """Custom install command: compile FFSP after the main install."""

    def run(self):
        _install.run(self)
        ffsp_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "shakermaker", "ffsp")
        compile_ffsp()
        _install_ffsp_binary(ffsp_dir)


class InplaceBuildExt(_build_ext):
    """build_ext that also compiles FFSP when building in place (setup.py build_ext --inplace)."""

    def initialize_options(self):
        _build_ext.initialize_options(self)
        if sys.platform == 'win32':
            # numpy's CPU-dispatch probing is useless here (no SIMD sources) and, with MSVC,
            # every probe appends the whole INCLUDE path again to the compiler: on a clean
            # build the cl.exe command line grows past the 32767-character Windows limit
            # and the first build dies with "[WinError 206] The filename or extension is
            # too long" (a second run only worked because the probes were then cached).
            self.disable_optimization = True

    def build_extension(self, ext):
        if sys.platform == 'win32':
            # Belt and braces for the same WinError 206: drop repeated include directories.
            for holder in (self.compiler, type(self.compiler)):
                dirs = getattr(holder, 'include_dirs', None)
                if isinstance(dirs, list):
                    dirs[:] = list(dict.fromkeys(dirs))
        _build_ext.build_extension(self, ext)

    def run(self):
        _build_ext.run(self)
        if self.inplace and not on_rtd:
            # FFSP is optional (only FFSPSource needs it); core.so above is already
            # built, so don't fail the whole `build_ext --inplace` command over it.
            try:
                compile_ffsp()
            except Exception as exc:
                print(f"[ffsp] WARNING: FFSP extension not built ({exc}); "
                      "shakermaker.core built fine, only FFSPSource is unavailable.")


# =============================================================================

cmdclass        = {'install': PostInstallCommand, 'build_ext': InplaceBuildExt}
command_options = {}

np_setup(
    name    = name,
    version = version,
    author  = author,
    author_email  = "info@joseabell.com",
    url           = "http://www.joseabell.com",
    description   = "Physics-based earthquake ground motion synthesis (FK Green's functions + DRM).",
    long_description = """\
        shakermaker
        -------------------------------------

        Create realistic seismograms!

        """,
    keywords = ["earthquake", "engineering", "drm", "simulation"],
    classifiers = [
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Fortran",
        "Development Status :: 5 - Production/Stable",
        "Environment :: Console",
        "Intended Audience :: Science/Research",
        "License :: GPL",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires = ">=3.8,<3.12",
    # Optional: psutil sizes Stage 2 buffers from the available RAM
    # (2 GB is assumed without it).
    package_dir = {'shakermaker': 'shakermaker'},
    packages = [
        "shakermaker",
        "shakermaker.cm_library",
        "shakermaker.sl_extensions",
        "shakermaker.slw_extensions",
        "shakermaker.stf_extensions",
        "shakermaker.tools",
        "shakermaker.ffsp",
        "shakermaker.sw4_exporter",
        "shakermaker.crust1",
    ],
    package_data = {
        'shakermaker.ffsp': [
            'ffsp_core.cpython-*.so',
            'ffsp_core.cpython-*.pyd',
            '*.f90', '*.f',
            'makefile', 'Makefile_f2py',
            'ffsp.pyf',
        ],
        'shakermaker.crust1': ['crust1.0/*'],
    },
    install_requires = [
        "numpy>=1.24",
        "scipy",
        "h5py",
    ],
    extras_require = {
        "mpi": ["mpi4py"],
        "perf": ["psutil"],
        "numba": ["numba"],
        "compression": ["hdf5plugin"],
        "plot": ["matplotlib", "pandas"],
        # GPU backend of the frequency-domain Stage 2 (run_inter, backend='gpu'): the CuPy wheel must match the
        # CUDA driver of the machine (cupy-cuda13x for a CUDA 13 driver), see the installation guide.
        "gpu": ["cupy-cuda12x"],
    },
    ext_modules     = ext_modules,
    cmdclass        = cmdclass,
    command_options = command_options,
)
