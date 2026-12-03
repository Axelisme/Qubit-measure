"""Import-safe BLAS defaults for pytest workers."""

import os


def configure_worker_blas_threads() -> None:
    """Default xdist workers to one BLAS thread without overriding callers."""
    # Set defaults before NumPy loads: OpenBLAS / MKL / OpenMP size their
    # pools when loaded. Serial runs keep their settings for CPU-bound tests.
    if os.environ.get("PYTEST_XDIST_WORKER"):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
