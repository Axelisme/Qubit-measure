"""Make Matplotlib callback failures independent of Qt state during pytest."""

from collections.abc import Callable, Iterable

import pytest

from tests._blas_environment import configure_worker_blas_threads

_patch_active = False


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config: pytest.Config) -> None:
    """Set the callback default before conftests and test modules can create registries."""
    global _patch_active
    if _patch_active:
        # The outer pytest invocation owns the patch and its cleanup.
        return

    # Matplotlib imports NumPy before the root conftest can set BLAS defaults.
    configure_worker_blas_threads()
    from matplotlib.cbook import CallbackRegistry

    original_init = CallbackRegistry.__init__

    def init(
        self: CallbackRegistry,
        exception_handler: Callable[[Exception], object] | None = None,
        *,
        signals: Iterable[object] | None = None,
    ) -> None:
        original_init(self, exception_handler, signals=signals)

    patch = pytest.MonkeyPatch()
    patch.setattr(CallbackRegistry, "__init__", init)
    _patch_active = True

    def restore() -> None:
        global _patch_active
        patch.undo()
        _patch_active = False

    early_config.add_cleanup(restore)
