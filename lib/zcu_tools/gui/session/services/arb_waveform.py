"""Session-owned arbitrary waveform asset service shared by every GUI host."""

from __future__ import annotations

from pathlib import Path
from tempfile import gettempdir
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.arb_waveform import (
    ArbWaveformPreviewResult,
    ArbWaveformWriteStatus,
)
from zcu_tools.resources.document_names import ARB_WAVEFORMS_DIRNAME
from zcu_tools.resources.waveform_assets import (
    ArbWaveformData,
    ArbWaveformDatabase,
    ArbWaveformInfo,
    FormulaRecipe,
    prepare_preview_series,
)

if TYPE_CHECKING:
    from zcu_tools.gui.session.state import SessionState
    from zcu_tools.gui.session.types import SessionEnv


ARB_WAVEFORMS_VERSION_KEY = "arb_waveforms"


class ArbWaveformService:
    """Select a repository from the current session environment per operation.

    The asset root is arb_waveforms under the current entry's database path.
    No root is retained between operations. Listing without project context
    returns an empty list; other operations raise
    FailedPreconditionError(reason_code="no_project"). Repository validation and
    filesystem failures propagate without changing revisions. Successful writes,
    renames and deletes bump the shared "arb_waveforms" version once.
    """

    def __init__(self, state: SessionState) -> None:
        self._state = state

    def root_path(self) -> Path:
        root = resolve_arb_waveform_root(self._state.session_env)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def list_data_keys(self) -> list[str]:
        root = try_resolve_arb_waveform_root(self._state.session_env)
        if root is None:
            return []
        return ArbWaveformDatabase(root).list()

    def list_infos(self) -> list[ArbWaveformInfo]:
        root = try_resolve_arb_waveform_root(self._state.session_env)
        if root is None:
            return []
        repository = ArbWaveformDatabase(root)
        return [repository.inspect(data_key) for data_key in repository.list()]

    def load_data(self, data_key: str) -> ArbWaveformData:
        return ArbWaveformDatabase(self.root_path()).load(data_key)

    def get_preview(self, data_key: str) -> ArbWaveformPreviewResult:
        data = self.load_data(data_key)
        return ArbWaveformPreviewResult(
            recipe=data.recipe,
            figure_path=render_preview_png(data, data_key=data_key),
        )

    def set_formula(
        self,
        data_key: str,
        recipe: FormulaRecipe | dict[str, object],
        *,
        overwrite: bool,
    ) -> ArbWaveformWriteStatus:
        repository = ArbWaveformDatabase(self.root_path())
        existed = repository.exists(data_key)
        repository.create_from_formula(data_key, recipe, overwrite=overwrite)
        self._state.version.bump(ARB_WAVEFORMS_VERSION_KEY)
        return "overwritten" if existed else "created"

    def import_data(
        self,
        data_key: str,
        *,
        idata: ArrayLike,
        qdata: ArrayLike | None,
        time: ArrayLike,
    ) -> ArbWaveformInfo:
        """Save raw I/Q and time (µs) without replacing an existing key.

        See ArbWaveformPort.import_data for input and error semantics.
        Bump the waveform version only after the repository returns metadata.
        """
        info = ArbWaveformDatabase(self.root_path()).import_data(
            data_key, idata=idata, qdata=qdata, time=time, overwrite=False
        )
        self._state.version.bump(ARB_WAVEFORMS_VERSION_KEY)
        return info

    def delete(self, data_key: str) -> None:
        ArbWaveformDatabase(self.root_path()).delete(data_key)
        self._state.version.bump(ARB_WAVEFORMS_VERSION_KEY)

    def rename(self, old_data_key: str, new_data_key: str) -> None:
        ArbWaveformDatabase(self.root_path()).rename(old_data_key, new_data_key)
        self._state.version.bump(ARB_WAVEFORMS_VERSION_KEY)


def resolve_arb_waveform_root(ctx: SessionEnv) -> Path:
    """Resolve arb_waveforms under the current entry database directory."""

    root = try_resolve_arb_waveform_root(ctx)
    if root is None:
        raise FailedPreconditionError(
            "No project database_path is configured.", reason_code="no_project"
        )
    return root


def try_resolve_arb_waveform_root(ctx: SessionEnv) -> Path | None:
    """Resolve entry-scoped arb_waveforms, or ``None`` before entry setup."""

    if not ctx.database_path:
        return None
    return Path(ctx.database_path) / ARB_WAVEFORMS_DIRNAME


def render_preview_png(
    data: ArbWaveformData, *, data_key: str, out_path: str | Path | None = None
) -> str:
    """Render static normalized I/Q/Abs preview PNG for agent and GUI adapters."""

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if out_path is None:
        out_path = Path(gettempdir()) / f"zcu_arb_waveform_{data_key}.png"
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(6.4, 4.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    # Agent/MCP PNG always uses normalized output; GUI dialog respects user toggle.
    series = prepare_preview_series(data, normalize=True)
    ax.plot(series.time, series.idata, label="I")
    ax.plot(series.time, series.qdata, label="Q")
    ax.plot(series.time, series.abs_data, label="Abs")
    ax.set_title(data_key)
    ax.set_xlabel("Time (us)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlim(float(series.time[0]), float(series.time[-1]))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    return str(path)
