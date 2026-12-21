"""RomanXYZ: mapping the three-dimensional Universe with Roman grism spectroscopy.

A community-developed open-source toolkit for Roman WFI grism data.
"""

from .parallel import limit_thread_oversubscription

# Pin BLAS/OpenMP to one thread per worker before NumPy is imported anywhere
# downstream; every heavy stage fans out with ProcessPoolExecutor.
limit_thread_oversubscription(xla=False)

__version__ = "0.2.0"


def run_user() -> str:
    """Login name of the user running the reduction (Linux, macOS or Windows), for the products' headers."""

    import getpass
    import os

    try:
        name = getpass.getuser()
    except Exception:  # noqa: BLE001 - no login name (e.g. a container without a passwd entry)
        name = os.environ.get("USER") or os.environ.get("LOGNAME") or os.environ.get("USERNAME") or ""
    name = "".join(c for c in str(name) if 32 < ord(c) < 127)   # FITS header text: printable ASCII
    return name or "unknown"
