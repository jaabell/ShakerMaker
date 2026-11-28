"""Import the compiled f2py extensions with a clear error when they do not match the running numpy.

An extension built against numpy 1.x fails under numpy 2.x with the obscure
``numpy.core.multiarray failed to import``; one built against numpy 2.x under numpy 1.x is outside
the supported range. f2py stores the numpy version of the build in the module's ``__version__``.
"""
import importlib

import numpy

_FIX = ("rebuild it in this environment: pip install -r requirements-dev.txt, then "
        "python setup.py build_ext --inplace (docs/web/guides/installation.md)")


def load_extension(name):
    """Return the extension module `name`, or raise ImportError saying how to rebuild it."""
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise ImportError(f"{name} is not built; {_FIX}") from error
    except ImportError as error:
        if "numpy" not in str(error):
            raise
        raise ImportError(f"{name} was built against another numpy than the running numpy "
                          f"{numpy.__version__}; {_FIX}") from error
    built = getattr(module, "__version__", None)
    if built is None:                    # shakermaker/core/ alone imports as a namespace package
        raise ImportError(f"{name} is not built; {_FIX}")
    if built.split(".")[0] != numpy.__version__.split(".")[0]:
        raise ImportError(f"{name} was built with numpy {built}, the running numpy is "
                          f"{numpy.__version__}; {_FIX}")
    return module
