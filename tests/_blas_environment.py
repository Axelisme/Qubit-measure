"""Import-safe BLAS defaults for pytest workers."""

import os


def configure_worker_blas_threads() -> None:
    """Set default thread limits before NumPy or another BLAS consumer loads.

    If PYTEST_XDIST_WORKER is nonempty, set each missing OMP_NUM_THREADS,
    OPENBLAS_NUM_THREADS, and MKL_NUM_THREADS to "1" in the current process.
    Preserve caller values and leave serial runs unchanged. This returns
    None and does not resize loaded thread pools. Environment write errors
    propagate.
    """
    if os.environ.get("PYTEST_XDIST_WORKER"):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
