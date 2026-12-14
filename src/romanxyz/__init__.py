"""RomanXYZ: mapping the three-dimensional Universe with Roman grism spectroscopy.

A community-developed open-source toolkit for Roman WFI grism data.
"""

from .parallel import limit_thread_oversubscription

# Pin BLAS/OpenMP to one thread per worker before NumPy is imported anywhere
# downstream; every heavy stage fans out with ProcessPoolExecutor.
limit_thread_oversubscription(xla=False)

__version__ = "0.2.0"
