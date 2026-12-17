"""Adapt Fluxdep's published GUI state to the shared v3 session contract."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.twotone import TwoTonePickState
from zcu_tools.gui.app.fluxdep.session_grid import SessionGrid
from zcu_tools.gui.app.fluxdep.state import (
    FitState,
    FluxDepState,
    SelectionState,
    SpectrumEntry,
)
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepFit,
    FluxdepSession,
    FluxdepSpectrum,
    FluxdepTwoTonePick,
    load_fluxdep_session,
    save_fluxdep_session,
)
from zcu_tools.simulate import value2flux


def _entry_from_file(name: str, scan: FluxdepSpectrum) -> SpectrumEntry:
    grid = SessionGrid.from_spectrum(scan)
    raw = grid.ordered()
    line = scan.alignment
    if line is not None:
        raw["fluxs"] = value2flux(raw["dev_values"], line.half, line.period)
    return SpectrumEntry(
        name=name,
        spec_type=scan.spec_type,
        raw=raw,
        points=(
            scan.points
            if scan.points is not None
            else NativePoints(dev_values=np.empty(0), freqs=np.empty(0))
        ),
        flux_half=line.half if line is not None else 0.0,
        flux_int=line.integer if line is not None else 0.0,
        flux_period=line.period if line is not None else 1.0,
        device=scan.device,
        unit=scan.unit,
        device_snapshot=scan.device_snapshot,
        aligned=line is not None,
        points_completed=scan.points is not None,
        alignment_source=line.source if line is not None else None,
        flux_jump=scan.flux_jump,
        region_mask=(
            grid.project_mask(scan.region_mask, sample=False)
            if scan.region_mask is not None
            else None
        ),
        onetone_state=grid.project_peaks(scan.onetone)
        if scan.onetone is not None
        else None,
        twotone_state=(
            TwoTonePickState(
                mask=grid.project_mask(scan.twotone.mask, sample=True),
                params=scan.twotone.params,
            )
            if scan.twotone is not None
            else None
        ),
        session_grid=grid,
        saved_onetone=scan.onetone,
    )


def _entry_to_file(entry: SpectrumEntry) -> FluxdepSpectrum:
    grid = entry.session_grid
    raw = entry.raw
    source = grid.source if grid is not None else None
    one, two, region = entry.onetone_state, entry.twotone_state, entry.region_mask
    if grid is not None:
        if one is not None:
            one = entry.saved_onetone or grid.file_peaks(one)
        if two is not None:
            two = replace(two, mask=grid.file_mask(two.mask, sample=True))
        if region is not None:
            region = grid.file_mask(region, sample=False)
    return FluxdepSpectrum(
        spec_type=entry.spec_type,
        device=entry.device,
        unit=entry.unit,
        dev_values=source.dev_values if source is not None else raw["dev_values"],
        freqs_ghz=source.freqs_ghz if source is not None else raw["freqs"],
        signals=source.signals if source is not None else raw["signals"],
        alignment=(
            FluxdepAlignment(
                half=entry.flux_half,
                integer=entry.flux_int,
                period=entry.flux_period,
                source=entry.alignment_source,
            )
            if entry.aligned
            else None
        ),
        points=entry.points if entry.points_completed else None,
        flux_jump=entry.flux_jump,
        device_snapshot=entry.device_snapshot,
        onetone=one,
        twotone=FluxdepTwoTonePick(params=two.params, mask=two.mask)
        if two is not None
        else None,
        region_mask=region,
    )


class SessionService:
    """Project published spectra and read or save analysis work without source-file I/O."""

    def __init__(self, state: FluxDepState) -> None:
        """Bind v3 persistence to the State owner."""
        self._state = state

    def open(self, filepath: str) -> None:
        """Replace analysis work after v3 decoding and projection succeed.

        Owner-thread only. Read errors propagate without replacing any state.
        Install the saved fit summary without reconstructing search diagnostics.
        """
        self._state.assert_owner_thread()
        data = load_fluxdep_session(filepath)
        entries = {
            name: _entry_from_file(name, scan) for name, scan in data.spectrums.items()
        }
        distance = data.min_distance
        selection = SelectionState(
            min_distance=distance or 0.0,
            published=distance is not None,
            search_points=data.search_points,
        )
        saved = data.fit
        fit = (
            FitState()
            if saved is None
            else FitState(
                params=saved.params,
                best_distance=saved.best_distance,
                quality=saved.quality,
                restored=True,
            )
        )
        settings = data.search_settings
        if settings is not None:
            transitions = settings.transitions.copy()
            fit = replace(
                fit,
                search_db=settings.database,
                EJb=settings.bounds.EJ,
                ECb=settings.bounds.EC,
                ELb=settings.bounds.EL,
                r_f=transitions.pop("r_f", None),
                sample_f=transitions.pop("sample_f", None),
                transitions=transitions,
            )
        self._state.replace_session(entries, selection, fit, settings)

    def capture_spectrums(self) -> dict[str, FluxdepSpectrum]:
        """Project the current spectra to session inputs in collection order without I/O.

        Owner-thread only. Published alignment, flux jump and snapshot accompany
        each source; raw arrays can share storage with current state.
        """
        self._state.assert_owner_thread()
        return {
            name: _entry_to_file(entry) for name, entry in self._state.spectrums.items()
        }

    def save(self, filepath: str, *, replace_existing: bool) -> str:
        """Atomically save the published work to filepath.

        The parent directory must exist. An existing destination raises
        FileExistsError unless replace_existing is True. On failure leave the
        destination and the current work unchanged.
        """
        self._state.assert_owner_thread()
        selection = self._state.selection
        fit = self._state.fit
        snapshot = FluxdepSession(
            spectrums=self.capture_spectrums(),
            min_distance=selection.min_distance if selection.published else None,
            search_points=selection.search_points,
            search_settings=self._state.search_settings,
            fit=FluxdepFit(
                params=fit.params, best_distance=fit.best_distance, quality=fit.quality
            )
            if fit.params is not None
            else None,
        )
        save_fluxdep_session(filepath, snapshot, replace=replace_existing)
        return filepath
