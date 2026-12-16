"""Passive state container for dispersive-fit-gui — shared by Controller and services.

Holds the single-flow analysis pipeline's state: the fluxonium inputs read from
a selected predictor file, the one loaded one-tone spectrum, its preprocessing result, and
the ``g`` / ``bare_rf`` tuning and fit state. ``VersionTable`` records changes to
those stage resources. Only the State owner writes results.

Unlike fluxdep (a *collection* of spectra), dispersive is single-onetone /
single-flow, so the aggregate holds one ``onetone`` rather than a dict. The
``fit_inputs`` field is the cross-app contract surface: it carries the
predictor's energies and flux frame, which dispersive consumes as its inputs.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace

from zcu_tools.analysis.dispersive.models import PreprocessResult
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.gui.owner import OwnerThreadGuard

# Re-export the shared counter type. Dispersive owns the keys documented below.
from zcu_tools.gui.version_table import (
    VersionTable as VersionTable,  # (re-export)
)
from zcu_tools.resources.predictor_file import PredictorFlux

logger = logging.getLogger(__name__)

# Version-table resource keys (see VersionTable docstring for the bump↔drop map).
PREDICTOR_VERSION_KEY = "predictor"
ONETONE_VERSION_KEY = "onetone"
PREPROCESS_VERSION_KEY = "preprocess"
FIT_VERSION_KEY = "fit"


@dataclass(frozen=True)
class FluxoniumInputs:
    """Selected predictor parameters, dispersive's hard inputs.

    Produced by fluxdep-gui and read by dispersive (the cross-app handoff). The
    fluxonium ``params`` = (EJ, EC, EL) GHz and the recorded ``flux`` drive the
    dispersive simulation.
    """

    params: tuple[float, float, float]  # (EJ, EC, EL) GHz
    flux: PredictorFlux  # recorded offset in Phi0, signed periods and device units


@dataclass
class OnetoneEntry:
    """One loaded one-tone spectrum (the single dispersive input spectrum).

    ``raw`` carries device values, projected Phi0, GHz frequencies and complex
    signals. ``device`` records the explicit predictor instrument used for the
    scan. ``unit`` retains the source axis unit (native for Labber).
    ``device_snapshot`` retains acquisition metadata for reprojecting other
    predictor devices; None means the source had no recorded snapshot.
    """

    name: str  # Absolute realpath identity of the loaded file.
    raw: SpectrumData  # dev_values / fluxs / freqs(GHz) / signals(complex)
    device: str = "unnamed_device"  # source identity; LoadService sets this explicitly
    unit: str = "native"  # source instrument-axis unit, no automatic conversion
    device_snapshot: Mapping[str, Mapping[str, object]] | None = None
    zero_devices: tuple[str, ...] = ()  # predictor devices without recorded values


@dataclass
class DispFitState:
    """The manually-tuned ``g`` / ``bare_rf`` result + its simulation resolution.

    Frequencies are stored in **GHz** throughout (the slider UI converts to/from
    MHz for display). ``g`` is None until the user accepts a tuning ("Use these
    g/r_f"); ``has_result`` keys off it. ``res_dim`` is the resonator-truncation
    the simulation used (``qub_dim`` / ``qub_cutoff`` are fixed in the predictor);
    the prediction always covers the full flux axis (there is no down-sampling).
    """

    g: float | None = None  # GHz
    bare_rf: float | None = None  # GHz
    res_dim: int = 4

    @property
    def has_result(self) -> bool:
        return self.g is not None


class DispersiveState:
    """Passive GUI state container for the dispersive analysis pipeline."""

    def __init__(self) -> None:
        self._owner_guard = OwnerThreadGuard()
        self.predictor: str | None = None  # loaded predictor JSON path
        self.fit_inputs: FluxoniumInputs | None = None
        self.onetone: OnetoneEntry | None = None
        self.preprocess: PreprocessResult | None = None
        self.disp_fit: DispFitState = DispFitState()
        self.version = VersionTable()

    # ------------------------------------------------------------------
    # Writers (services call these on the Qt main thread only).
    # ------------------------------------------------------------------

    def set_fit_inputs(
        self,
        inputs: FluxoniumInputs,
        *,
        predictor: str | None = None,
        onetone: OnetoneEntry | None = None,
    ) -> None:
        """Install validated inputs, with an optional already-reprojected spectrum.

        Replacing the inputs drops preprocessing and accepted tuning. Pass the
        one-tone projected with the new frame to keep it; otherwise clear it.
        """
        self._assert_owner()
        self.fit_inputs = inputs
        self.predictor = predictor
        if onetone is not None:
            self.set_onetone(onetone)
        else:
            self.onetone = None
            self.version.drop_prefix(ONETONE_VERSION_KEY)
            self._invalidate_spectrum_results()
        self.disp_fit = DispFitState()
        self.version.bump(PREDICTOR_VERSION_KEY)
        logger.debug("set_fit_inputs: params=%s", inputs.params)

    def set_predictor_path(self, path: str) -> None:
        """Update the selected file path without replacing equivalent inputs."""
        self._assert_owner()
        self.predictor = path

    def set_onetone(self, entry: OnetoneEntry) -> None:
        """Record the loaded one-tone; drops the stale preprocess + fit.

        New raw data invalidates any prior preprocessing (and the fit derived
        from it), so those version keys are dropped and the cached results
        cleared — a downstream reader never sees results for the old spectrum.
        """
        self._assert_owner()
        self.onetone = entry
        self.version.bump(ONETONE_VERSION_KEY)
        self._invalidate_spectrum_results()
        logger.debug("set_onetone: name=%r", entry.name)

    def set_preprocess(self, result: PreprocessResult) -> None:
        """Record the preprocessing result; drop a fit from a different signature.

        Re-running preprocessing with different smoothing makes a prior fit stale,
        so a result whose ``signature`` differs from the new one invalidates the
        recorded fit.
        """
        self._assert_owner()
        prior_sig = self.preprocess.signature if self.preprocess is not None else None
        self.preprocess = result
        if prior_sig is not None and prior_sig != result.signature:
            self.disp_fit = replace(self.disp_fit, g=None)
            self.version.drop_prefix(FIT_VERSION_KEY)
        self.version.bump(PREPROCESS_VERSION_KEY)

    def set_disp_result(self, g: float, bare_rf: float, *, res_dim: int) -> None:
        """Record the manually-tuned g / bare_rf result + its simulation resolution."""
        self._assert_owner()
        self.disp_fit = replace(self.disp_fit, g=g, bare_rf=bare_rf, res_dim=res_dim)
        self.version.bump(FIT_VERSION_KEY)
        logger.debug("set_disp_result: g=%s bare_rf=%s", g, bare_rf)

    def _invalidate_spectrum_results(self) -> None:
        self.preprocess = None
        self.disp_fit = replace(self.disp_fit, g=None)
        self.version.drop_prefix(PREPROCESS_VERSION_KEY)
        self.version.drop_prefix(FIT_VERSION_KEY)

    def _assert_owner(self) -> None:
        self._owner_guard.assert_owner()
