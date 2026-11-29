import os as _os

if _os.name == "nt":
    # The Fortran extensions need the Intel runtime DLLs; Python >= 3.8 does not search PATH for them, so the
    # oneAPI compiler bin directory is added when it exists (ONEAPI_ROOT, set by setvars, or the default install).
    _intel_bin = _os.path.join(_os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI"),
                               "compiler", "latest", "bin")
    if _os.path.isdir(_intel_bin):
        _os.add_dll_directory(_intel_bin)

# Core simulation engine
from shakermaker.shakermaker import ShakerMaker
from shakermaker.crustmodel import CrustModel
from shakermaker.pointsource import PointSource
from shakermaker.faultsource import FaultSource
from shakermaker.station import Station, StationObserver
from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.sourcetimefunction import SourceTimeFunction
from shakermaker.ffspsource import FFSPSource

# Source time function extensions (lightweight, no heavy external dependencies)
from shakermaker.stf_extensions import Dirac, Discrete, Brune, Gaussian, SRF2

# Single source of truth for the package version (see shakermaker/version.py).
from shakermaker.version import shakermaker_version as __version__

__all__ = [
    "__version__",
    # Core
    "ShakerMaker",
    "CrustModel",
    "PointSource",
    "FaultSource",
    "Station",
    "StationList",
    "StationListWriter",
    "StationObserver",
    "SourceTimeFunction",
    "FFSPSource",
    # Source time functions
    "Dirac",
    "Discrete",
    "Brune",
    "Gaussian",
    "SRF2",
]


import sys

try:
    from mpi4py import MPI
    rank = MPI.COMM_WORLD.Get_rank()
except Exception:
    rank = 0


BANNER = r"""
    ▄████████     ▄█    █▄     ▄████████     ▄█   ▄█▄    ▄████████    ▄████████
    ███    ███   ███    ███    ███    ███    ███ ▄███▀   ███    ███   ███    ███
    ███    █▀    ███    ███    ███    ███    ███▐██▀     ███    █▀    ███    ███
    ███         ▄███▄▄▄▄███▄▄  ███    ███   ▄█████▀     ▄███▄▄▄      ▄███▄▄▄▄██▀
  ▀███████████  ▀███▀▀▀▀███▀  ▀███████████  ▀█████▄    ▀▀███▀▀▀     ▀▀███▀▀▀▀▀
           ███   ███    ███    ███    ███    ███▐██▄     ███    █▄   ▀███████████
     ▄█    ███   ███    ███    ███    ███    ███ ▀███▄   ███    ███   ███    ███
   ▄████████▀    ███    █▀     ███    █▀     ███   ▀█▀   ██████████   ███    ███
                                                                      ███    ███

         ▄▄▄▄███▄▄▄▄      ▄████████    ▄█   ▄█▄    ▄████████    ▄████████
       ▄██▀▀▀███▀▀▀██▄   ███    ███    ███ ▄███▀   ███    ███   ███    ███
       ███   ███   ███   ███    ███    ███▐██▀     ███    █▀    ███    ███
       ███   ███   ███   ███    ███   ▄█████▀     ▄███▄▄▄      ▄███▄▄▄▄██▀
       ███   ███   ███ ▀███████████  ▀▀█████▄    ▀▀███▀▀▀     ▀▀███▀▀▀▀▀
       ███   ███   ███   ███    ███    ███▐██▄     ███    █▄   ▀███████████
       ███   ███   ███   ███    ███    ███ ▀███▄   ███    ███   ███    ███
        ▀█   ███   █▀    ███    █▀     ███   ▀█▀   ██████████   ███    ███
                                                                ███    ███

  Easily create physically-realistic earthquake ground motions for engineering and seismology! 

  Author   = Jose A. Abell, Jorge Crempien D., and Matias Recabarren

  Modified = Patricio Palacios B. | Nicolás Mora Bowen | José Abell | Ladruno Team - 2026

  FK core: Lupei Zhu & Rivera - https://www.eas.slu.edu/People/LZhu/home.html
  FFSP source: (c) 2005 Pengcheng Liu, modifications by Chen Ji (2020)
  Code obtained from the original authors and adapted within ShakerMaker.
"""


FALLBACK_BANNER = """
============================================================
                        ShakerMaker
============================================================

  Easily create physically-realistic earthquake ground motions
  for engineering and seismology!

  Author   = Jose A. Abell, Jorge Crempien D., and Matias Recabarren
  Modified = Patricio Palacios B. | Nicolás Mora Bowen | José Abell | Ladruno Team - 2026

  FK core: Lupei Zhu & Rivera - https://www.eas.slu.edu/People/LZhu/home.html
  FFSP source: (c) 2005 Pengcheng Liu, modifications by Chen Ji (2020)
  Code obtained from the original authors and adapted within ShakerMaker.
"""


if rank == 0:
    try:
        print(BANNER)
    except UnicodeEncodeError:
        print(FALLBACK_BANNER)







#    ▄████████    ▄█    █▄       ▄████████    ▄█   ▄█▄    ▄████████    ▄████████   ▄▄▄▄███▄▄▄▄      ▄████████    ▄█   ▄█▄    ▄████████    ▄████████
#   ███    ███   ███    ███     ███    ███   ███ ▄███▀   ███    ███   ███    ███ ▄██▀▀▀███▀▀▀██▄   ███    ███   ███ ▄███▀   ███    ███   ███    ███
#   ███    █▀    ███    ███     ███    ███   ███▐██▀     ███    █▀    ███    ███ ███   ███   ███   ███    ███   ███▐██▀     ███    █▀    ███    ███
#   ███         ▄███▄▄▄▄███▄▄   ███    ███  ▄█████▀     ▄███▄▄▄      ▄███▄▄▄▄██▀ ███   ███   ███   ███    ███  ▄█████▀     ▄███▄▄▄      ▄███▄▄▄▄██▀
# ▀███████████ ▀▀███▀▀▀▀███▀  ▀███████████ ▀▀█████▄    ▀▀███▀▀▀     ▀▀███▀▀▀▀▀   ███   ███   ███ ▀███████████ ▀▀█████▄    ▀▀███▀▀▀     ▀▀███▀▀▀▀▀  
#          ███   ███    ███     ███    ███   ███▐██▄     ███    █▄  ▀███████████ ███   ███   ███   ███    ███   ███▐██▄     ███    █▄  ▀███████████
#    ▄█    ███   ███    ███     ███    ███   ███ ▀███▄   ███    ███   ███    ███ ███   ███   ███   ███    ███   ███ ▀███▄   ███    ███   ███    ███
#  ▄████████▀    ███    █▀      ███    █▀    ███   ▀█▀   ██████████   ███    ███  ▀█   ███   █▀    ███    █▀    ███   ▀█▀   ██████████   ███    ███
#                                            ▀                        ███    ███                                ▀                        ███    ███


#    ▄████████    ▄█    █▄       ▄████████    ▄█   ▄█▄    ▄████████    ▄████████ 
#   ███    ███   ███    ███     ███    ███   ███ ▄███▀   ███    ███   ███    ███ 
#   ███    █▀    ███    ███     ███    ███   ███▐██▀     ███    █▀    ███    ███ 
#   ███         ▄███▄▄▄▄███▄▄   ███    ███  ▄█████▀     ▄███▄▄▄      ▄███▄▄▄▄██▀ 
# ▀███████████ ▀▀███▀▀▀▀███▀  ▀███████████ ▀▀█████▄    ▀▀███▀▀▀     ▀▀███▀▀▀▀▀   
#          ███   ███    ███     ███    ███   ███▐██▄     ███    █▄  ▀███████████ 
#    ▄█    ███   ███    ███     ███    ███   ███ ▀███▄   ███    ███   ███    ███ 
#  ▄████████▀    ███    █▀      ███    █▀    ███   ▀█▀   ██████████   ███    ███ 
#                                            ▀                        ███    ███ 
#    ▄▄▄▄███▄▄▄▄      ▄████████    ▄█   ▄█▄    ▄████████    ▄████████            
#  ▄██▀▀▀███▀▀▀██▄   ███    ███   ███ ▄███▀   ███    ███   ███    ███            
#  ███   ███   ███   ███    ███   ███▐██▀     ███    █▀    ███    ███            
#  ███   ███   ███   ███    ███  ▄█████▀     ▄███▄▄▄      ▄███▄▄▄▄██▀            
#  ███   ███   ███ ▀███████████ ▀▀█████▄    ▀▀███▀▀▀     ▀▀███▀▀▀▀▀              
#  ███   ███   ███   ███    ███   ███▐██▄     ███    █▄  ▀███████████            
#  ███   ███   ███   ███    ███   ███ ▀███▄   ███    ███   ███    ███            
#   ▀█   ███   █▀    ███    █▀    ███   ▀█▀   ██████████   ███    ███            
#                                 ▀                        ███    ███            


#                                                             ▄█████▀ 

#  ▄█          ▄████████ ████████▄     ▄████████ ███    █▄  ███▄▄▄▄    ▄██████▄  
# ███         ███    ███ ███   ▀███   ███    ███ ███    ███ ███▀▀▀██▄ ███    ███ 
# ███         ███    ███ ███    ███   ███    ███ ███    ███ ███   ███ ███    ███ 
# ███         ███    ███ ███    ███  ▄███▄▄▄▄██▀ ███    ███ ███   ███ ███    ███ 
# ███       ▀███████████ ███    ███ ▀▀███▀▀▀▀▀   ███    ███ ███   ███ ███    ███ 
# ███         ███    ███ ███    ███ ▀███████████ ███    ███ ███   ███ ███    ███ 
# ███▌    ▄   ███    ███ ███   ▄███   ███    ███ ███    ███ ███   ███ ███    ███ 
# █████▄▄██   ███    █▀  ████████▀    ███    ███ ████████▀   ▀█   █▀   ▀██████▀  
# ▀                                   ███    ███                                 

 # ███████╗ ██╗  ██╗  █████╗  ██╗  ██╗ ███████╗ ██████╗  ███╗   ███╗  █████╗  ██╗  ██╗ ███████╗ ██████╗ 
 # ██╔════╝ ██║  ██║ ██╔══██╗ ██║ ██╔╝ ██╔════╝ ██╔══██╗ ████╗ ████║ ██╔══██╗ ██║ ██╔╝ ██╔════╝ ██╔══██╗
 # ███████╗ ███████║ ███████║ █████╔╝  █████╗   ██████╔╝ ██╔████╔██║ ███████║ █████╔╝  █████╗   ██████╔╝
 # ╚════██║ ██╔══██║ ██╔══██║ ██╔═██╗  ██╔══╝   ██╔══██╗ ██║╚██╔╝██║ ██╔══██║ ██╔═██╗  ██╔══╝   ██╔══██╗
 # ███████║ ██║  ██║ ██║  ██║ ██║  ██╗ ███████╗ ██║  ██║ ██║ ╚═╝ ██║ ██║  ██║ ██║  ██╗ ███████╗ ██║  ██║
 # ╚══════╝ ╚═╝  ╚═╝ ╚═╝  ╚═╝ ╚═╝  ╚═╝ ╚══════╝ ╚═╝  ╚═╝ ╚═╝     ╚═╝ ╚═╝  ╚═╝ ╚═╝  ╚═╝ ╚══════╝ ╚═╝  ╚═╝