"""Worker-count and thread-oversubscription helpers (ported from SAPPHIRES).

Every heavy stage fans out over processes, so each worker runs its numerical libraries on ``worker_threads`` threads
(default 1; config key ``worker_threads`` or ``$ROMANXYZ_WORKER_THREADS``):

* BLAS / OpenMP / numexpr / numba through their environment variables (read when the library loads) and, for a
  library already loaded in the parent before the pool forked (OpenBLAS keeps the parent's thread count), through
  its runtime call (:func:`limit_loaded_libraries`);
* JAX's XLA CPU runtime (the roman_disperser trace model): its thread pools -- ``tf_XLAEigen``, ``tf_foreach`` --
  are TensorFlow-library threads, not a TensorFlow import; ``NPROC`` sizes the intra-op (Eigen) pool, which is the one
  that runs work, and must be set before the backend starts in the worker (it starts lazily, on the first trace).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NPROC",                 # XLA CPU client: size of its intra-op (Eigen) thread pool (else one thread per CPU)
)
#: XLA flag that keeps single ops on the calling thread (malformed flags are ignored by XLA, so only valid ones here)
XLA_SINGLE = "--xla_cpu_multi_thread_eigen=false"
#: CPUs left to the system, I/O and other jobs by the default worker count
RESERVED_CPUS = 8


def worker_threads() -> int:
    """Threads per worker: ``$ROMANXYZ_WORKER_THREADS`` (set from the config key ``worker_threads``), default 1."""

    try:
        return max(1, int(os.environ.get("ROMANXYZ_WORKER_THREADS", "1")))
    except ValueError:
        return 1


def limit_thread_oversubscription(threads: int | None = None, force: bool = False, xla: bool = True) -> None:
    """Cap BLAS/OpenMP (and with ``xla``, XLA) threads through the environment (``force``: also over values the user
    set).  The package import calls it with ``xla=False``: a serial run keeps JAX's thread pool (batched traces in the
    contamination step run ~10x faster on it); pool workers get ``xla=True`` from :func:`worker_pool_initializer`."""

    n = str(int(threads if threads is not None else worker_threads()))
    for name in THREAD_ENV_VARS:
        if name == "NPROC" and not xla:
            continue
        if force:
            os.environ[name] = n
        else:
            os.environ.setdefault(name, n)
    if n == "1" and xla:
        flags = os.environ.get("XLA_FLAGS", "")
        flags = " ".join(f for f in flags.split() if f.startswith("--"))    # drop the old malformed default
        if "xla_cpu_multi_thread_eigen" not in flags:
            flags = f"{flags} {XLA_SINGLE}".strip()
        os.environ["XLA_FLAGS"] = flags


def limit_loaded_libraries(threads: int = 1) -> list[str]:
    """Set the thread count of BLAS / OpenMP libraries already loaded in this process (a forked worker inherits the
    parent's OpenBLAS, sized when it loaded); returns the libraries changed.  threadpoolctl when installed, else the
    libraries' own calls found through ``/proc/self/maps`` (Linux)."""

    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(int(threads))
        return ["threadpoolctl"]
    except ImportError:
        pass
    import ctypes

    try:
        with open("/proc/self/maps", encoding="utf-8") as fh:
            paths = {line.split()[-1] for line in fh if "/" in line}
    except OSError:
        return []
    calls = (("openblas", ("openblas_set_num_threads", "openblas_set_num_threads64_")),
             ("mkl_rt", ("MKL_Set_Num_Threads",)),
             ("omp", ("omp_set_num_threads",)))
    done = []
    for path in sorted(paths):
        name = os.path.basename(path).lower()
        for key, symbols in calls:
            if key not in name or ".so" not in name:
                continue
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            for sym in symbols:
                if hasattr(lib, sym):
                    getattr(lib, sym)(int(threads))
                    done.append(f"{name}:{sym}")
                    break
    return done


def logical_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 2


def default_workers(reserve: int = RESERVED_CPUS) -> int:
    """Default worker count: the CPUs this process may use (logical, SMT included) minus ``reserve`` (8): 56 on the
    64-CPU reduction machine.  Workers are single-threaded (:func:`worker_threads`), so one per CPU."""

    n = logical_cpus()
    return max(1, n - reserve) if n > reserve + 1 else max(1, n // 2)


def resolve_workers(n_workers=None, config: dict | None = None) -> int:
    """``n_workers`` if given, else the config's ``n_workers``, else :func:`default_workers`."""

    for v in (n_workers, (config or {}).get("n_workers")):
        if v:
            return max(1, int(v))
    return default_workers()


def worker_pool_initializer() -> None:
    """Pool initializer: one thread per library in this worker (see the module docstring)."""

    n = worker_threads()
    limit_thread_oversubscription(n, force=True)
    limit_loaded_libraries(n)


def pool_context():
    """Multiprocessing context for a worker pool: ``fork`` (the default) unless JAX is running here.

    Forking a process whose JAX backend has started its threads can deadlock
    the children.  That happens when an earlier step ran serially in this
    process and evaluated the roman_disperser trace model; later pools then
    use ``forkserver``.
    """

    import multiprocessing
    import os
    import sys

    forced = os.environ.get("ROMANXYZ_POOL_CONTEXT", "").strip().lower()
    if forced in ("fork", "forkserver", "spawn"):
        # forkserver / spawn: workers do not inherit the parent's heap (a 1e6-row catalogue read in the parent grows every
        # forked worker by GBs through copy-on-write: 2.5 GB private per tracecal worker on the v1.0p deep catalogue)
        return multiprocessing.get_context(forced)
    if "jax" in sys.modules:
        try:
            from jax._src import xla_bridge

            started = xla_bridge.backends_are_initialized()
        except Exception:  # noqa: BLE001 - private API; assume the worst
            started = True
        if started:
            return multiprocessing.get_context("forkserver")
    return None


def map_workers(func, tasks: list, n_workers: int = 1) -> list:
    """Run ``func`` over ``tasks`` serially or in a process pool, preserving order."""

    if n_workers <= 1 or len(tasks) <= 1:
        return [func(task) for task in tasks]
    results = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), initializer=worker_pool_initializer,
                             mp_context=pool_context()) as pool:
        futures = {pool.submit(func, task): index for index, task in enumerate(tasks)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return results
