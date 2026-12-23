"""The f2py command line of setup.py survives a repository path with spaces.

f2py's meson backend joins its file arguments into one string and splits it at every space, so the command must
name the sources relative to the build directory. setup.py runs setup() on import, so the helper is read from
its source.
"""

import ast
import os
import shutil
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scope():
    with open(os.path.join(ROOT, "setup.py")) as f:
        tree = ast.parse(f.read())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("f2py_command", "stage_sources")]
    scope = {"os": os, "sys": sys, "shutil": shutil}
    exec(compile(ast.Module(nodes, []), "setup.py", "exec"), scope)
    return scope


def _helper():
    return _scope()["f2py_command"]


def test_command_names_no_absolute_path():
    cmd = _helper()("core", "core.pyf", ["a.f", "fft.c"], ["openmp"], ["-std=legacy"])
    flags = ("--f77flags", "--f90flags")
    assert not [a for a in cmd[1:] if " " in a and not a.startswith(flags)]
    assert not [a for a in cmd[1:] if os.path.isabs(a)]
    assert cmd[cmd.index("-c") + 1:cmd.index("--backend")] == ["in/core.pyf", "in/a.f", "in/fft.c"]
    assert cmd[cmd.index("--dep") + 1] == "openmp"


def test_sources_are_staged_with_their_headers(tmp_path):
    scope = _scope()
    src, build = tmp_path / "a b" / "core", tmp_path / "c d"
    src.mkdir(parents=True)
    build.mkdir()
    for n in ("core.pyf", "a.f", "x.h", "ignored.so"):
        (src / n).write_text("")
    scope["stage_sources"](str(src), str(build), "core.pyf", ["a.f"])
    assert sorted(os.listdir(build / "in")) == ["a.f", "core.pyf", "x.h"]
