# The two Fortran extensions, shakermaker.core (FK engine) and shakermaker.ffsp.ffsp_core (FFSP
# rupture generator), are built the same way: numpy's f2py with its meson backend. That needs
# numpy >= 2.0, meson, ninja and a Fortran compiler (gfortran on Linux/macOS, Intel ifx with
# MSVC on Windows); the pinned versions are in requirements-dev.txt and the steps in
# docs/web/guides/installation.md. Python 3.10 to 3.12 are tested.
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
import os
import sys
import shutil
import sysconfig
import subprocess
import tempfile

on_rtd = os.environ.get('READTHEDOCS') == 'True'

name    = "shakermaker"

# Single source of truth for the package version: shakermaker/version.py
_version_globals = {}
with open(os.path.join(os.path.dirname(__file__), "shakermaker", "version.py")) as _vf:
    exec(_vf.read(), _version_globals)
version = _version_globals["shakermaker_version"]

release = "0.01"
author  = "Jose A. Abell, Jorge Crempien D., and Matias Recabarren"

here = os.path.dirname(os.path.abspath(__file__))
numpy_min = (2, 0)

if sys.platform == 'win32':
    fortran_compiler = os.environ.get("FC", "ifx")
    # ifx emits upper-case names without the trailing underscore that the f2py wrappers and fft.c call
    # (subgreen_, fftr_); numpy.distutils passed these two flags as well
    core_fflags = ["/extend-source:132", "/names:lowercase", "/assume:underscore"]
    ffsp_fflags = ["/names:lowercase", "/assume:underscore"]
else:
    fortran_compiler = os.environ.get("FC", "gfortran")
    core_fflags = ["-ffixed-line-length-132", "-Wno-tabs", "-Wno-unused-dummy-argument"]
    # without -std=legacy gfortran >= 10 rejects the argument type mismatches of ffsp_tool.f
    ffsp_fflags = ["-std=legacy"]

# module name -> (source directory, signature file, sources, Fortran flags, meson dependencies)
f2py_modules = {
    "shakermaker.core": (
        "shakermaker/core", "core.pyf",
        ["subgreen.f", "subgreen2.f", "subfocal.f", "subfk.f", "subtrav.f", "tau_p.f",
         "kernel.f", "prop.f", "source.f", "bessel.f", "haskell.f", "fft.c", "Complex.c"],
        core_fflags, ["openmp"]),
    "shakermaker.ffsp.ffsp_core": (
        "shakermaker/ffsp", "ffsp.pyf",
        ["ffsp_wrapper.f90", "ffsp_comm.f90", "spfield_n.f90", "dcf_subs_1.f90",
         "slip_rate.f90", "ffsp_tool.f"],
        ffsp_fflags, []),
}


def _which(tool):
    """tool on PATH or next to the running interpreter (a venv called by its full path)."""
    return shutil.which(tool) or shutil.which(tool, path=os.path.dirname(sys.executable))


def check_toolchain():
    """Stop with one line naming what is missing, before anything is built or replaced."""
    try:
        import numpy
    except ImportError:
        sys.exit("setup.py: numpy is not installed; run: pip install -r requirements-dev.txt")
    found = tuple(int(x) for x in numpy.__version__.split(".")[:2])
    if found < numpy_min:
        sys.exit(f"setup.py: numpy {numpy.__version__} found, the build needs numpy >= 2.0 "
                 "(f2py meson backend); run: pip install -r requirements-dev.txt")
    for tool in ("meson", "ninja", fortran_compiler):
        if not _which(tool):
            sys.exit(f"setup.py: '{tool}' not found on PATH (needed to build the Fortran "
                     "extensions); see docs/web/guides/installation.md")


def f2py_command(module, pyf, sources, deps, fflags):
    """The f2py command line, to run with cwd=build_dir after the sources were staged in build_dir/in.

    f2py's meson backend joins its file arguments into one string and splits it at every space, so
    an absolute path with a space (a checkout under "My Documents") is cut in two. The sources are
    copied to build_dir/in and named relative to build_dir, the include directory relative to
    build_dir/src, where meson compiles; no path of the repository or of the build directory is
    passed to f2py.
    """
    cmd = [sys.executable, "-m", "numpy.f2py", "-c", *[f"in/{f}" for f in [pyf, *sources]],
           "--backend", "meson", "-I../in", "--build-dir", "src", "-m", module]
    for dep in deps:
        cmd += ["--dep", dep]
    if fflags:
        cmd += ["--f77flags=" + " ".join(fflags), "--f90flags=" + " ".join(fflags)]
    return cmd


def stage_sources(src_dir, build_dir, pyf, sources):
    """Copy the files of one module (and the headers they include) to build_dir/in."""
    staged = os.path.join(build_dir, "in")
    os.makedirs(staged)
    for f in [pyf, *sources, *[h for h in os.listdir(src_dir) if h.endswith(".h")]]:
        shutil.copy2(os.path.join(src_dir, f), staged)


class F2pyBuildExt(build_ext):
    """Builds every extension with f2py's meson backend, in place or into the wheel.

    The new module replaces the old one only after f2py succeeded, so a failed build never
    leaves the tree without a working .so/.pyd.
    """

    def finalize_options(self):
        # --build-temp given to build_ext or to build: keep it. Checked before finalizing, because the
        # default path differs per platform (build/temp.<plat> on Linux, build/temp.<plat>/Release with
        # MSVC on Windows), so it cannot be recognised afterwards by its parent directory.
        self._explicit_temp = (self.build_temp is not None
                               or "build_temp" in self.distribution.get_option_dict("build"))
        build_ext.finalize_options(self)
        self._own_temp = None

    def run(self):
        if self.extensions:
            check_toolchain()
        self._failed_optional = set()
        if not self._explicit_temp:
            # The default build/temp.* is replaced by a fresh directory outside the source tree: a
            # synced checkout (Dropbox, OneDrive) locks files under build/ during the link step and
            # carries build/ to other machines. An explicit --build-temp is kept. Created here and
            # not in finalize_options, so that commands that only finalize build_ext (egg_info, as
            # pip runs it for the metadata) leave no empty directory behind.
            self._own_temp = self.build_temp = tempfile.mkdtemp(prefix="shakermaker-build-")
        build_ext.run(self)
        if self._own_temp:
            if self._failed_optional:
                # keep the meson logs of the failed optional module for reading
                print(f"[f2py] build directory kept for the logs of {', '.join(sorted(self._failed_optional))}: "
                      f"{self._own_temp}", flush=True)
            else:
                shutil.rmtree(self._own_temp, ignore_errors=True)

    def copy_extensions_to_source(self):
        # the --inplace copy step (run() above, after build_extensions()) iterates every
        # extension and expects a build artifact for each; an extension build_extension()
        # warned-and-skipped (ffsp_core when it fails) has none, so exclude it here instead
        # of letting distutils' copy_file error out over a file that was never built.
        good = [e for e in self.extensions if e.name not in self._failed_optional]
        saved, self.extensions = self.extensions, good
        try:
            build_ext.copy_extensions_to_source(self)
        finally:
            self.extensions = saved

    def build_extension(self, ext):
        src_dir, pyf, sources, fflags, deps = f2py_modules[ext.name]
        src_dir = os.path.join(here, src_dir)
        module = ext.name.rsplit(".", 1)[1]
        build_dir = os.path.join(os.path.abspath(self.build_temp), module)
        shutil.rmtree(build_dir, ignore_errors=True)
        os.makedirs(build_dir)
        stage_sources(src_dir, build_dir, pyf, sources)
        cmd = f2py_command(module, pyf, sources, deps, fflags)
        env = dict(os.environ)
        env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
        env["FC"] = fortran_compiler
        if sys.platform != 'win32':
            # Some Python builds (python-build-standalone, used by mise and uv) ship a python.pc
            # with a wrong prefix, and meson then misses Python.h; the include path is reliable.
            env["CPATH"] = sysconfig.get_paths()["include"] + os.pathsep + env.get("CPATH", "")
        print(f"[f2py] building {ext.name} (meson, {fortran_compiler})", flush=True)
        result = subprocess.run(cmd, cwd=build_dir, env=env)      # f2py leaves the module here
        built = [f for f in os.listdir(build_dir)
                 if f.startswith(module + ".") and f.endswith((".so", ".pyd"))]
        if result.returncode != 0 or not built:
            if not built:
                # f2py can exit 0 without leaving a module, so the exit code alone does not say what failed
                msg = (f"setup.py: f2py failed to build {ext.name}: no {module}.so/.pyd in {build_dir} "
                       f"(f2py exit code {result.returncode})")
            else:
                msg = f"setup.py: f2py exited with code {result.returncode} building {ext.name}"
            if ext.name == "shakermaker.core":
                # required: every pipeline (run, run_inter) needs the FK kernel.
                sys.exit(f"{msg}; read the compiler errors above")
            # optional: only FFSPSource needs ffsp_core; don't fail the whole build/install
            # over it once shakermaker.core (built first, see f2py_modules) already succeeded.
            print(f"[ffsp] WARNING: {msg}; shakermaker.core built fine, only FFSPSource "
                  "is unavailable. Read the compiler errors above.", flush=True)
            self._failed_optional.add(ext.name)
            return
        target = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        shutil.copy2(os.path.join(build_dir, built[0]), target)
        print(f"[f2py] {ext.name} -> {target}", flush=True)


ext_modules = [] if on_rtd else [Extension(n, sources=[]) for n in f2py_modules]

setup(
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
    python_requires = ">=3.10",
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
            '*.f90', '*.f',
            'makefile', 'Makefile_f2py',
            'ffsp.pyf',
        ],
        'shakermaker.crust1': ['crust1.0/*'],
    },
    install_requires = [
        "numpy>=2.0",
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
    cmdclass        = {'build_ext': F2pyBuildExt},
)
