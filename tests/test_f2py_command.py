"""The f2py command line of setup.py survives a repository path with spaces.

f2py's meson backend joins its file arguments into one string and splits it at every space, so the command must
name the sources relative to the build directory. setup.py runs setup() on import, so the helper is read from
its source.
"""

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _helper():
    with open(os.path.join(ROOT, "setup.py")) as f:
        tree = ast.parse(f.read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "f2py_command")
    scope = {"os": os, "sys": sys}
    exec(compile(ast.Module([node], []), "setup.py", "exec"), scope)
    return scope["f2py_command"]


def test_paths_with_spaces_are_relative():
    repo = os.path.join(os.sep, "home", "u", "01. Brain", "11. GitHub", "ShakerMaker")
    src = os.path.join(repo, "shakermaker", "core")
    build = os.path.join(repo, "build", "temp.linux", "core")
    cmd = _helper()(build, src, "core.pyf", ["a.f", "fft.c"], "core", ["openmp"], ["-std=legacy"])
    flags = ("--f77flags", "--f90flags")
    assert not [a for a in cmd[1:] if a.isspace() or (" " in a and not a.startswith(flags))]
    files = cmd[cmd.index("-c") + 1:cmd.index("--backend")]
    assert [os.path.normpath(os.path.join(build, f)) for f in files] == [
        os.path.join(src, n) for n in ("core.pyf", "a.f", "fft.c")]
    include = next(a for a in cmd if a.startswith("-I"))[2:]
    assert os.path.normpath(os.path.join(build, "src", include)) == src
    assert cmd[cmd.index("--dep") + 1] == "openmp"


def test_unreachable_relative_path_with_spaces_stops():
    with pytest.raises(SystemExit, match="spaces"):
        _helper()("build x", "src y", "p.pyf", ["a.f"], "m", [], [])
