"""Worker-count and thread-oversubscription helpers (ported from SAPPHIRES)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "XLA_FLAGS",
)


def limit_thread_oversubscription(threads: int = 1) -> None:
    """Cap BLAS/OpenMP threads unless the user has already chosen a value."""

    for name in THREAD_ENV_VARS:
        if name == "XLA_FLAGS":
            os.environ.setdefault(name, "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
        else:
            os.environ.setdefault(name, str(int(threads)))


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) // 2)


def worker_pool_initializer() -> None:
    limit_thread_oversubscription()


def map_workers(func, tasks: list, n_workers: int = 1) -> list:
    """Run ``func`` over ``tasks`` serially or in a process pool, preserving order."""

    if n_workers <= 1 or len(tasks) <= 1:
        return [func(task) for task in tasks]
    results = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), initializer=worker_pool_initializer) as pool:
        futures = {pool.submit(func, task): index for index, task in enumerate(tasks)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return results
