"""Derive a predictor flux frame from aligned flux-dependence spectra."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, product
from math import copysign, isclose, isfinite, remainder
from statistics import mean
from types import MappingProxyType
from typing import Literal

from zcu_tools.analysis._device_units import recorded_device_unit
from zcu_tools.analysis.flux import (
    DevicePeriod,
    FluxFrame,
    offset_for_flux,
    require_compatible_device_units,
)

from .models import DeviceSnapshotValue

_Direction = Literal[1, -1]


@dataclass(frozen=True)
class FrameScan:
    """One aligned spectrum, in the scan and snapshot instruments' native units.

    name identifies the spectrum in diagnostics; device is the scanned
    instrument and unit is its axis label (None, blank, "native" or "a.u."
    if unrecorded). half is the scanned value at half flux; period is its
    finite nonzero span per Phi0 (only its magnitude matters). snapshot maps
    instrument names to acquisition values and unit labels. None means no
    snapshot was recorded; an empty mapping means one was recorded without
    values. segment is the flux-jump segment assigned by the caller, with
    equal numbers identifying a shared offset.
    """

    name: str
    device: str
    unit: str | None
    half: float
    period: float
    snapshot: Mapping[str, DeviceSnapshotValue] | None
    segment: int


@dataclass(frozen=True)
class DerivedFluxFrame:
    """An aligned frame and diagnostics for ambiguities and missing data.

    frame contains the offset in [0, 0.5] Phi0 and signed native periods, in
    first scan order by device. warnings contains messages for the caller to
    present, or is empty if no diagnostic is needed. Obtain this result from
    derive_flux_frame.
    """

    frame: FluxFrame
    warnings: tuple[str, ...]
    _candidate_signs: tuple[tuple[_Direction, ...], ...] = field(repr=False)

    def relative_direction(self, first: str, second: str) -> Literal[1, -1] | None:
        """Return 1 for a same-sign device pair and -1 for opposite signs.

        first and second name devices in the frame. Return None if either is
        absent, no solution was found, or self-consistent solutions disagree
        on the pair's relative sign. The individual device signs need not
        be unique when the pair's relative sign is fixed.
        """
        names = tuple(self.frame.devices)
        if first not in names or second not in names:
            return None
        i, j = names.index(first), names.index(second)
        directions = {signs[i] == signs[j] for signs in self._candidate_signs}
        if len(directions) != 1:
            return None
        return 1 if directions.pop() else -1


@dataclass(frozen=True)
class PeriodWritebackPlan:
    """The calibrated period writes and any direction warnings, without I/O.

    periods maps swept devices to signed periods in their native units per Phi0,
    in frame order. Unscanned devices are omitted. warnings explains conflicts
    and directions that had to default to positive.
    """

    periods: Mapping[str, float]
    warnings: tuple[str, ...]


def plan_period_writeback(
    existing: Mapping[str, float], derived: DerivedFluxFrame
) -> PeriodWritebackPlan:
    """Translate a derived frame into updates for existing signed native periods.

    Pass the component's finite nonzero prior periods by device, or an empty
    mapping for a new calibration. Keep existing signs even on conflict and
    warn. Sign each new device through the first shared device in frame order
    with a resolved relative direction; if none is available, use positive
    and warn.

    With no prior periods, use the derived signs even if some are ambiguous.
    This matches the predictor; the data may rule out an all-positive solution.
    Present derived.warnings alongside the plan warnings. Use all positive
    periods and add a plan warning only when the entire frame was guessed
    (no self-consistent solution or no snapshots for a multi-device frame).

    Raise ValueError naming any device with an invalid prior period. This does
    not read component fields, compare units, or change an offset.
    """
    for name, period in existing.items():
        try:
            DevicePeriod(period)
        except ValueError as exc:
            raise ValueError(f"Device {name!r}: {exc}") from exc

    # ADR-0082: Keep calibrated directions; relative signs only orient new devices.
    devices = derived.frame.devices
    if not existing:
        first = next(iter(devices))
        # A device agrees with itself in any solution, but not in a guessed frame.
        if derived.relative_direction(first, first) is not None:
            return PeriodWritebackPlan(
                MappingProxyType({name: dev.period for name, dev in devices.items()}),
                (),
            )
        return PeriodWritebackPlan(
            MappingProxyType({name: abs(dev.period) for name, dev in devices.items()}),
            (
                "Using all positive component periods because the entire frame was guessed.",
            ),
        )

    shared = tuple(name for name in devices if name in existing)
    warnings = _direction_conflicts(existing, derived, shared)
    periods: dict[str, float] = {}
    for name, dev in devices.items():
        sign = _writeback_sign(name, existing, derived, shared)
        if sign is None:
            warnings.append(
                f"Using a positive component period for {name!r}: no shared device "
                "with a resolved relative direction."
            )
            sign = 1.0
        periods[name] = copysign(dev.period, sign)
    return PeriodWritebackPlan(MappingProxyType(periods), tuple(warnings))


def _direction_conflicts(
    existing: Mapping[str, float], derived: DerivedFluxFrame, shared: tuple[str, ...]
) -> list[str]:
    warnings: list[str] = []
    for first, second in combinations(shared, 2):
        relative = derived.relative_direction(first, second)
        stored = copysign(1.0, existing[first]) * copysign(1.0, existing[second])
        if relative is not None and relative != stored:
            warnings.append(
                f"Derived directions for {first!r} and {second!r} conflict with "
                "the component; keeping its existing directions."
            )
    return warnings


def _writeback_sign(
    name: str,
    existing: Mapping[str, float],
    derived: DerivedFluxFrame,
    shared: tuple[str, ...],
) -> float | None:
    if name in existing:
        return existing[name]
    for anchor in shared:
        relative = derived.relative_direction(anchor, name)
        if relative is not None:
            return copysign(1.0, existing[anchor]) * relative
    return None


def derive_flux_frame(scans: Sequence[FrameScan]) -> DerivedFluxFrame:
    """Infer a signed flux frame from aligned scans in the supplied order.

    Average the absolute periods per swept device. Compare each segment's
    half-flux equations modulo one, using a pairwise tolerance of 0.05 Phi0.
    The last usable equation fixes the offset; fold it to [0, 0.5] Phi0,
    reversing all signs if necessary. Prefer the most positive signs, with
    earlier devices breaking ties. Warn when directions are ambiguous or
    when no consistent direction assignment exists. For a single device,
    warn about inconsistent offsets, not the direction chosen by folding.

    For multiple devices, a scan without a snapshot normally supplies only
    its period and axis unit. If all snapshots are missing, use the final
    scan's half and guess positive relative directions. Otherwise, warn
    about missing fixed values and treat them as zero. Ignore snapshot
    entries for the swept device and for devices that are never swept.

    Device units use the first recorded label from a sweep axis or used
    snapshot, defaulting to "native". Raise ValueError for incompatible
    recorded units, no scans, invalid device names or periods, or invalid
    values used in the equations. No inputs change and no files are written.
    """
    if not scans:
        raise ValueError("at least one aligned spectrum is required")
    spans = _average_spans(scans)
    equations, units, snapshot_warnings = _scan_equations(scans, tuple(spans))
    periods = {
        device: DevicePeriod(span, units.get(device, "native"))
        for device, span in spans.items()
    }
    if not equations:
        last = scans[-1]
        warning = (
            f"No snapshots available; using the half position from spectrum {last.name!r} "
            f"and guessing positive relative directions for {', '.join(map(repr, periods))}."
        )
        return _guessed_frame(
            periods, {last.device: last.half}, (*snapshot_warnings, warning)
        )

    candidates = _consistent_candidates(periods, equations)
    if not candidates:
        warning = "No consistent flux offset within each segment. Check the flux jump markers."
        if len(periods) > 1:
            names = ", ".join(map(repr, periods))
            warning += f" Guessing positive relative directions for {names}."
        return _guessed_frame(periods, equations[-1][1], (*snapshot_warnings, warning))
    offset, signs = max(
        candidates, key=lambda candidate: _sign_preference(candidate[1])
    )
    candidate_signs = tuple(directions for _, directions in candidates)
    warnings = (
        *snapshot_warnings,
        *_ambiguity_warnings(tuple(periods), candidate_signs),
    )
    frame = FluxFrame(offset, _signed_devices(periods, signs))
    return DerivedFluxFrame(frame, warnings, candidate_signs)


def _guessed_frame(
    periods: Mapping[str, DevicePeriod],
    last_values: Mapping[str, float],
    warnings: tuple[str, ...],
) -> DerivedFluxFrame:
    """Use positive relative directions when no signs can be inferred."""
    positive: _Direction = 1
    offset, signs = _reduce_offset(
        offset_for_flux(periods, last_values, flux=0.5), (positive,) * len(periods)
    )
    return DerivedFluxFrame(
        FluxFrame(offset, _signed_devices(periods, signs)), warnings, ()
    )


def _consistent_candidates(
    periods: Mapping[str, DevicePeriod],
    equations: Sequence[tuple[int, Mapping[str, float]]],
) -> list[tuple[float, tuple[_Direction, ...]]]:
    """Enumerate reduced frames whose inferred offsets agree in every segment."""
    positive: _Direction = 1
    negative: _Direction = -1
    candidates: list[tuple[float, tuple[_Direction, ...]]] = []
    for other_signs in product((positive, negative), repeat=len(periods) - 1):
        signs = (positive, *other_signs)
        devices = _signed_devices(periods, signs)
        offsets = [
            (segment, offset_for_flux(devices, values, flux=0.5))
            for segment, values in equations
        ]
        if _offsets_agree(offsets):
            candidates.append(_reduce_offset(offsets[-1][1], signs))
    return candidates


def _offsets_agree(offsets: Sequence[tuple[int, float]]) -> bool:
    """Check each within-segment pair's circular distance against 0.05 Phi0."""
    segments: dict[int, list[float]] = defaultdict(list)
    for segment, offset in offsets:
        if not isfinite(offset):
            raise ValueError("derived flux offset must be finite")
        segments[segment].append(offset % 1.0)
    for segment_offsets in segments.values():
        for first, second in combinations(segment_offsets, 2):
            distance = abs(remainder(first - second, 1.0))
            if distance > 0.05 and not isclose(
                distance, 0.05, rel_tol=0, abs_tol=1e-15
            ):
                return False
    return True


def _sign_preference(
    signs: tuple[_Direction, ...],
) -> tuple[int, tuple[_Direction, ...]]:
    """Prefer more positive signs, breaking ties in first device order."""
    return signs.count(1), signs


def _ambiguity_warnings(
    devices: tuple[str, ...], candidates: tuple[tuple[_Direction, ...], ...]
) -> tuple[str, ...]:
    """List individual devices whose signs differ even after frame reduction."""
    ambiguous = [
        repr(device)
        for i, device in enumerate(devices)
        if len({signs[i] for signs in candidates}) > 1
    ]
    if not ambiguous:
        return ()
    return (f"Ambiguous direction for {', '.join(ambiguous)}; using preferred signs.",)


def _average_spans(scans: Sequence[FrameScan]) -> dict[str, float]:
    """Average the unsigned J2 spans in first instrument order."""
    spans: dict[str, list[float]] = {}
    for scan in scans:
        period = DevicePeriod(scan.period)
        spans.setdefault(scan.device, []).append(abs(period.period))
    return {device: mean(values) for device, values in spans.items()}


def _scan_equations(
    scans: Sequence[FrameScan], devices: tuple[str, ...]
) -> tuple[list[tuple[int, dict[str, float]]], dict[str, str], tuple[str, ...]]:
    """Prepare segment equations, their native unit labels and snapshot warnings."""
    equations: list[tuple[int, dict[str, float]]] = []
    units: dict[str, str] = {}
    warnings: list[str] = []
    for scan in scans:
        _record_unit(units, scan.device, scan.unit)
        if len(devices) > 1 and scan.snapshot is None:
            warnings.append(
                f"Spectrum {scan.name!r} has no snapshot; excluded from offset equations."
            )
            continue
        values = {scan.device: scan.half}
        for device in devices:
            if device == scan.device:
                continue
            # A one-device scan can proceed without a snapshot; it never reaches here.
            entry = scan.snapshot.get(device) if scan.snapshot is not None else None
            if entry is None:
                warnings.append(
                    f"Spectrum {scan.name!r} has no snapshot value for {device!r}; assuming zero."
                )
                continue
            values[device] = entry["value"]
            _record_unit(units, device, entry["unit"])
        equations.append((scan.segment, values))
    return equations, units, tuple(warnings)


def _record_unit(units: dict[str, str], device: str, unit: str | None) -> None:
    """Keep the first recorded label and check any later label against it."""
    require_compatible_device_units(device, unit, units.get(device))
    recorded = recorded_device_unit(unit)
    if recorded is not None:
        units.setdefault(device, recorded)


def _signed_devices(
    periods: Mapping[str, DevicePeriod], signs: tuple[_Direction, ...]
) -> dict[str, DevicePeriod]:
    """Apply signs in device order without changing native units."""
    return {
        device: DevicePeriod(sign * span.period, span.unit)
        for (device, span), sign in zip(periods.items(), signs, strict=True)
    }


def _reduce_offset(
    offset: float, signs: tuple[_Direction, ...]
) -> tuple[float, tuple[_Direction, ...]]:
    """Reduce the last offset, reversing every sign if it exceeds half a flux."""
    if not isfinite(offset):
        raise ValueError("derived flux offset must be finite")
    offset %= 1.0
    if offset > 0.5:
        return 1.0 - offset, tuple(-1 if sign == 1 else 1 for sign in signs)
    return offset, signs
