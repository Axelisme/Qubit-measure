"""Common carrier frame with explicit SW2 beat channels and secular CF4.

This numerical owner does not choose dispatch order or retain a cache. Products
are immutable model-only data. Admission is row-local and must be repeated for
current gains, envelopes and duration, even when coefficients are reused.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..engine import EnvelopeSpec
from ..kernel import SegmentTable
from ..secular import ModelSource, SecularModel
from ._common_frame import (
    Channels,
    adaptive,
    amplitudes,
    coefficients,
    first_order_channels,
    pack_entries,
    remainder_channels,
    remainder_estimates,
)
from ._rwa_numeric import RWAGuardMetric, RWAUncomputed
from ._secular import LabBathStep, SecularBathMap, common_frame_dressing_rate

# These are calibrated indicators, not rigorous trace-distance certificates.
# The retained-grid coherent maximum is 0.00146942; the nearest known
# >2e-3 density error starts at 0.00262360. A 0.0018 limit leaves 22.5%
# headroom above retained inputs and 31.4% clearance below that failure.
# This deliberately rejects five other qualified inputs; bath stays unchanged.
_COHERENT_LIMIT, _BATH_LIMIT = 0.0018, 0.01
_MAX_STEP_NS, _PHASE_CYCLES = 8.0, 0.08
COMMON_FRAME_POLICY = (
    "common-frame-sw2-v1",
    _COHERENT_LIMIT,
    _BATH_LIMIT,
    _MAX_STEP_NS,
    _PHASE_CYCLES,
)


def coefficient_keys(
    table: SegmentTable, rows: NDArray[np.int64], source: ModelSource
) -> NDArray[np.void]:
    """Hash complete coefficient physics; gains, phases and envelopes stay row-local.

    Source identity describes the complete builder. Model identity and level
    describe the local basis, bath and drives. Labels and the retained SW2 set
    are deterministic functions of these inputs under COMMON_FRAME_POLICY.
    """
    dc = source.model((0,) * table.level.shape[1]).identity
    keys = np.empty(len(rows), dtype="V32")
    for index, row in enumerate(rows):
        count = int(table.tones[row])
        model = table.model(source, row)
        digest = sha256(repr((dc, model.identity, COMMON_FRAME_POLICY)).encode())
        for values in (
            table.level[row],
            table.tone_port[row, :count],
            table.tone_frequency_ghz[row, :count],
        ):
            digest.update(values.tobytes())
        keys[index] = np.void(digest.digest())
    return keys


@dataclass(frozen=True)
class CommonFrame:
    """Immutable model-only coefficients for numerical admission and playback.

    model: full secular model, including basis, rates and drive quadratures.
    ports: ordered model drive indices (one or two, duplicates permitted).
    frequencies_ghz: matching signed carriers in cycles/ns, read-only copy.
    step_ns: CF4 step ceiling from active first/SW2 frequencies, capped at 8 ns
        and 0.08 cycles of the fastest retained channel, with no cost cutoff.
    channels: opaque native first/SW2 Hamiltonian and endpoint generators.
        Frequencies use angular ns**-1 there.
    remainder: (monomials,M,M) absolute omitted-channel GHz coefficients.
    monomials: (terms,2*tones) exponents of signed tone gains; degrees: their
        total orders (2, 3 or 4). Grouping sums absolute ordered coefficients.
    slow_norms, fast_norms: (2*tones,) spectral norms in GHz/gain for BCH tail.
    bath: borrowed physical-level bath map, or None for model-only callers.
    Callers use nbytes for owned array accounting, excluding borrowed data and
    Python metadata. The caller owns residency.
    """

    model: SecularModel
    ports: tuple[int, ...]
    frequencies_ghz: NDArray[np.float64]
    step_ns: float
    channels: Channels
    remainder: NDArray[np.float64]
    monomials: NDArray[np.int64]
    degrees: NDArray[np.int64]
    slow_norms: NDArray[np.float64]
    fast_norms: NDArray[np.float64]
    bath: SecularBathMap | None

    @property
    def nbytes(self) -> int:
        """Owned array bytes, excluding borrowed data and scalar metadata."""
        arrays: list[np.ndarray] = [
            self.frequencies_ghz,
            self.remainder,
            self.monomials,
            self.degrees,
            self.slow_norms,
            self.fast_norms,
        ]
        arrays.extend(value for value in self.channels if isinstance(value, np.ndarray))
        return sum(array.nbytes for array in arrays)


@dataclass(frozen=True)
class CommonFrameAdmission:
    """Current row's detuning-aware indicators, not mathematical certificates.

    accepted: coherent sum <= 0.0018, bath <= 0.01, no denominator rejection.
    reason: 'accepted', 'denominator', 'coherent', or 'bath'. Dispatch
        must use an existing algorithm for every rejected row.
    step_ns, steps: CF4 base step in ns and ceil(duration/step), at least one.
    eta: maximum absolute matrix row sum of peak-weighted SW generators.
    second, third, fourth: omitted order-2/3/4 channel integral indicators.
    tail: fifth-and-higher BCH norm tail, without oscillatory cancellation.
    derivative: envelope-derivative omission indicator.
    bath: first-order oscillatory dressing plus secular T*gamma*eta**2 and,
        with common-bath transfer, its leading Strang splitting defect.
    Denominator exits have zero indicators, which do not imply accuracy.
    Slow-propagator detuning changes and mixed bath/envelope higher orders are
    not rigorously bounded. These are calibrated admission data only.
    """

    accepted: bool
    reason: str
    step_ns: float
    steps: int
    eta: float = 0.0
    second: float = 0.0
    third: float = 0.0
    fourth: float = 0.0
    tail: float = 0.0
    derivative: float = 0.0
    bath: float = 0.0

    @property
    def coherent(self) -> float:
        """Sum of omitted coherent channels, BCH tail and derivative indicator."""
        return self.second + self.third + self.fourth + self.tail + self.derivative


@dataclass(frozen=True)
class CommonFrameDiagnostic:
    """Read-only row-local common-frame guard values, not density-error bounds.

    accepted is the numerical guard result, independent of dispatch pricing.
    reason is 'accepted', 'carrier' (zero mean), 'denominator', 'coherent', or
    'bath'. denominator_min_ghz is the smallest absolute SW denominator in GHz;
    it must exceed 1e-10. It is uncomputed after carrier rejection.
    coherent is the dimensionless sum of second, third, fourth, tail and
    derivative, compared inclusively with the coherent admission threshold.
    bath is the dimensionless oscillatory dressing plus secular T*gamma*eta**2.
    With common-bath groups it also includes the leading splitting defect from
    coherence transfer. It is compared inclusively with the bath threshold.
    eta is the dimensionless maximum absolute peak-weighted SW matrix row sum.
    second, third and fourth are dimensionless omitted-channel integral
    indicators at each order. tail is the dimensionless fifth-and-higher BCH
    norm tail without cancellation. derivative is the dimensionless envelope
    slope omission indicator. All six are already computed by admission.

    RWAUncomputed marks numeric work skipped after carrier/denominator rejection,
    never a zero estimate. Coherent rejection still exposes bath and every
    component because the guard computes them together. These calibrated
    indicators do not certify full-density or whole-sequence accuracy.
    """

    accepted: bool
    reason: str
    denominator_min_ghz: float | RWAUncomputed = RWAUncomputed()
    coherent: RWAGuardMetric | RWAUncomputed = RWAUncomputed()
    bath: RWAGuardMetric | RWAUncomputed = RWAUncomputed()
    eta: float | RWAUncomputed = RWAUncomputed()
    second: float | RWAUncomputed = RWAUncomputed()
    third: float | RWAUncomputed = RWAUncomputed()
    fourth: float | RWAUncomputed = RWAUncomputed()
    tail: float | RWAUncomputed = RWAUncomputed()
    derivative: float | RWAUncomputed = RWAUncomputed()


def common_frame_diagnostic(
    model: SecularModel,
    ports: tuple[str, str],
    frequencies_ghz: tuple[float, float],
    amplitudes: tuple[float, float],
    duration_ns: float,
    *,
    envelopes: tuple[EnvelopeSpec, EnvelopeSpec] | None = None,
) -> CommonFrameDiagnostic:
    """Query the numerical common_frame guard for one fixed-flux two-tone row.

    model is the row's energy-basis model, including segment shifts. ports are
    two model drive names, possibly equal. Matching carriers are finite signed
    GHz; amplitudes are finite signed dimensionless gains; duration is finite
    nonnegative ns. envelopes supplies each tone's complete constant or sampled
    envelope, defaulting to unity. Full-envelope peak/slope bounds also apply to
    slices; phase, envelope offsets and input density do not affect admission.

    Returns frozen computed values and RWAUncomputed for skipped work. Zero mean
    carrier returns accepted=False, as does a failed SW denominator. Admission
    is independent of the Engine's per-segment budget and pricing; acceptance
    means this row is admissible, not that default dispatch will select it.
    Explicit collapse operators, unknown ports, invalid lengths, nonfinite
    values or negative duration raise ValueError. Numerical construction failures propagate. The query builds one
    temporary coefficient product, evaluates admission once, and does not evolve
    a density, select a family, modify inputs/history or retain preparations.
    """
    if model.collapse_operators:
        raise ValueError("common_frame does not support explicit collapse operators")
    if len(ports) != 2 or len(frequencies_ghz) != 2 or len(amplitudes) != 2:
        raise ValueError("common-frame diagnostic requires two tones")
    names = [drive.name for drive in model.drives]
    if any(port not in names for port in ports):
        raise ValueError("unknown common-frame drive port")
    if envelopes is None:
        envelopes = (EnvelopeSpec("constant"), EnvelopeSpec("constant"))
    if len(envelopes) != 2:
        raise ValueError("common-frame diagnostic requires two envelopes")
    indices = tuple(names.index(port) for port in ports)
    table = SegmentTable(
        timeline=np.zeros(1, dtype=np.int64),
        start_ns=np.zeros(1),
        duration_ns=np.array([duration_ns]),
        level=np.array([model.level], dtype=np.int64),
        tones=np.array([2], dtype=np.int64),
        tone_port=np.array([indices], dtype=np.int64),
        tone_frequency_ghz=np.array([frequencies_ghz]),
        tone_amplitude=np.array([amplitudes]),
        tone_theta_rad=np.zeros((1, 2)),
        tone_envelope=np.array([[0, 1]], dtype=np.int64),
        tone_envelope_offset_ns=np.zeros((1, 2)),
        envelopes=envelopes,
    )
    frequencies = table.tone_frequency_ghz[0]
    if zero_mean_carrier(frequencies):
        return CommonFrameDiagnostic(False, "carrier")
    frame = build_common_frame(model, indices, frequencies)
    admission = admit_common_frame(frame, table, 0)
    if admission.reason == "denominator":
        return CommonFrameDiagnostic(
            False, admission.reason, frame.channels.denominator_min
        )
    return CommonFrameDiagnostic(
        admission.accepted,
        admission.reason,
        frame.channels.denominator_min,
        RWAGuardMetric(admission.coherent, _COHERENT_LIMIT),
        RWAGuardMetric(admission.bath, _BATH_LIMIT),
        admission.eta,
        admission.second,
        admission.third,
        admission.fourth,
        admission.tail,
        admission.derivative,
    )


def _step(frequency: float) -> float:
    return min(_MAX_STEP_NS, _PHASE_CYCLES / max(frequency, 1e-12))


def _monomial_inventory(count: int):
    monomials = []
    degrees = []
    powers = 5 ** np.arange(count, dtype=np.int64)
    groups = np.full(5**count, -1, dtype=np.int64)
    for degree in (2, 3, 4):
        for indices in combinations_with_replacement(range(count), degree):
            exponents = np.bincount(indices, minlength=count)
            groups[int(exponents @ powers)] = len(monomials)
            monomials.append(exponents)
            degrees.append(degree)
    return (
        np.array(monomials, dtype=np.int64),
        np.array(degrees, dtype=np.int64),
        groups,
        powers,
    )


def _first_order_step(energies, full, frequencies) -> float:
    carrier = float(frequencies.mean())
    labels = np.rint(energies / carrier)
    mask = labels[:, None] - labels[None, :] + 1 == 0
    active = np.any(np.abs(full[:, mask]) > 1e-16, axis=1)
    frequency = float(np.max(np.abs(frequencies[active] - carrier), initial=0))
    return _step(frequency)


def zero_mean_carrier(frequencies_ghz: NDArray[np.float64]) -> bool:
    """Return whether a nonempty finite carrier vector has |mean| < 1e-10 GHz.

    Such carriers cannot define a common frame. This input precondition is
    separate from cost estimates and numerical admission.
    """
    return abs(float(np.mean(frequencies_ghz))) < 1e-10


def common_frame_steps(
    model: SecularModel,
    ports: tuple[int, ...],
    frequencies_ghz: NDArray[np.float64],
    duration_ns: float,
) -> float:
    """Estimate first-order playback steps for dispatch pricing, not admission.

    Inputs match build_common_frame, plus the positive row duration in ns.
    Return max(1, duration/step) without rounding or building SW2/remainders.
    A zero mean carrier returns inf because no common frame can be built.
    Numerical guards alone determine the valid carrier-spacing range.
    """
    if zero_mean_carrier(frequencies_ghz):
        return np.inf
    full = np.array(
        [
            (model.drives[p].in_phase_ghz - 1j * model.drives[p].quadrature_ghz) / 2
            for p in ports
        ]
    )
    step = _first_order_step(
        model.energies_ghz - model.energies_ghz[0], full, frequencies_ghz
    )
    return max(1.0, duration_ns / step)


def common_frame_strengths(
    model: SecularModel, ports: tuple[int, ...], frequencies_ghz: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return (tones, states) absolute SW row sums for cold-cost risk pricing.

    Inputs match build_common_frame. Only first-order algebra is built, not SW2
    or remainder tensors. Multiplying each tone by its gain/envelope peak and
    summing gives the eta used by the build-risk cost model. This value is not
    an admission decision or an accuracy veto. Zero mean carrier returns inf
    so dispatch retains the original solver rather than building an invalid frame.
    """
    if zero_mean_carrier(frequencies_ghz):
        return np.full((len(ports), len(model.energies_ghz)), np.inf)
    full = np.array(
        [
            (model.drives[p].in_phase_ghz - 1j * model.drives[p].quadrature_ghz) / 2
            for p in ports
        ]
    )
    generators = first_order_channels(
        model.energies_ghz - model.energies_ghz[0], full, frequencies_ghz
    )[-1]
    return np.abs(generators).sum(axis=2).reshape(len(ports), 2, -1).sum(axis=1)


def build_common_frame(
    model: SecularModel,
    ports: tuple[int, ...],
    frequencies_ghz: NDArray[np.float64],
    *,
    check_guard: bool = True,
    bath: SecularBathMap | None = None,
) -> CommonFrame:
    """Build a reusable one/two-tone model-only common-frame product.

    ports are ordered indices into model.drives; carriers are finite signed GHz
    with nonzero mean. Raises ValueError for invalid domain inputs. Gains,
    phases, duration and sampled envelopes do not enter these coefficients.
    Labels are round((E-E0)/mean(f)). Retain first-order matching labels and
    ordered second-order SW beat/two-photon channels. Endpoint SW dressing
    restores the omitted fast channels to first order.

    Active SW2 channels set the CF4 step ceiling without a cost cutoff.
    A denominator failure or check_guard=False skips remainder construction.
    Equal signed monomials share packed absolute remainder matrices.
    Arrays are read-only. Pass the cached bath for this model's physical level
    when a ModelSource is available; None builds the bath only when needed.
    """
    frequencies = np.array(frequencies_ghz, dtype=np.float64, copy=True)
    if (
        not 1 <= len(ports) <= 2
        or frequencies.shape != (len(ports),)
        or not np.isfinite(frequencies).all()
        or zero_mean_carrier(frequencies)
        or any(p < 0 or p >= len(model.drives) for p in ports)
    ):
        raise ValueError(
            "common frame requires one/two valid ports and finite carriers with nonzero mean"
        )
    ports = tuple(int(port) for port in ports)
    energies = model.energies_ghz - model.energies_ghz[0]
    full = np.array(
        [
            (model.drives[p].in_phase_ghz - 1j * model.drives[p].quadrature_ghz) / 2
            for p in ports
        ]
    )
    channels = coefficients(energies, full, frequencies)
    active_channels = np.any(np.abs(channels.operators) > 1e-16, axis=(1, 2))
    slow_frequency = float(
        np.max(np.abs(channels.omega[active_channels]), initial=0) / (2 * np.pi)
    )
    step = _step(slow_frequency)
    monomials = np.empty((0, 2 * len(ports)), dtype=np.int64)
    degrees = np.empty(0, dtype=np.int64)
    remainder = np.empty((0, len(energies), len(energies)))
    slow_norms, fast_norms = np.empty(0), np.empty(0)
    arrays: list[np.ndarray] = [
        frequencies,
        remainder,
        monomials,
        degrees,
        slow_norms,
        fast_norms,
    ]
    arrays.extend(value for value in channels if isinstance(value, np.ndarray))
    for array in arrays:
        array.setflags(write=False)
    frame = CommonFrame(
        model,
        ports,
        frequencies,
        step,
        channels,
        remainder,
        monomials,
        degrees,
        slow_norms,
        fast_norms,
        bath,
    )
    return with_guard_indicators(frame) if check_guard else frame


def with_guard_indicators(frame: CommonFrame) -> CommonFrame:
    """Add accuracy-only coefficients without rebuilding playback arrays."""
    channels = frame.channels
    if channels.denominator_min <= 1e-10 or len(frame.slow_norms):
        return frame
    count = 2 * len(frame.ports)
    energies = frame.model.energies_ghz - frame.model.energies_ghz[0]
    labels = np.rint(energies / float(frame.frequencies_ghz.mean()))
    monomials, degrees, groups, powers = _monomial_inventory(count)
    remainder = remainder_channels(channels, labels, groups, powers)
    slow_norms = np.array(
        [np.linalg.norm(channels.operators[a], 2) for a in range(count)]
    )
    fast_norms = np.array(
        [
            np.linalg.norm(channels.signed[a] - channels.operators[a], 2)
            for a in range(count)
        ]
    )
    for array in (monomials, degrees, remainder, slow_norms, fast_norms):
        array.setflags(write=False)
    return replace(
        frame,
        remainder=remainder,
        monomials=monomials,
        degrees=degrees,
        slow_norms=slow_norms,
        fast_norms=fast_norms,
    )


def _validate_row(frame: CommonFrame, table: SegmentTable, row: int) -> None:
    if not 0 <= row < len(table.timeline):
        raise ValueError("common-frame row is out of range")
    count = int(table.tones[row])
    if (
        count != len(frame.ports)
        or tuple(table.tone_port[row, :count]) != frame.ports
        or not np.array_equal(
            table.tone_frequency_ghz[row, :count], frame.frequencies_ghz
        )
        or tuple(table.level[row]) != frame.model.level
    ):
        raise ValueError("common-frame row does not match model/ports/carriers")
    if table.flux_waveform is not None and (
        table.flux_waveform_available is None
        or table.flux_waveform_available[table.timeline[row]]
    ):
        raise ValueError("common frame requires fixed flux")


def _row_envelopes(frame: CommonFrame, table: SegmentTable, row: int):
    count = len(frame.ports)
    envelopes = [table.envelopes[i] for i in table.tone_envelope[row, :count]]
    counts = np.array([len(e.samples) for e in envelopes], dtype=np.int64)
    width = max(1, int(counts.max()))
    times = np.zeros((count, width))
    values = np.ones((count, width), dtype=np.complex128)
    for a, envelope in enumerate(envelopes):
        if counts[a]:
            times[a, : counts[a]] = envelope.sample_ns
            values[a, : counts[a]] = envelope.samples
    return (
        table.tone_amplitude[row, :count],
        table.tone_theta_rad[row, :count],
        table.tone_envelope_offset_ns[row, :count],
        times,
        values,
        counts,
    )


def _row_bounds(frame: CommonFrame, table: SegmentTable, row: int):
    count = len(frame.ports)
    peaks, slopes = np.ones(count), np.zeros(count)
    for a, index in enumerate(table.tone_envelope[row, :count]):
        envelope = table.envelopes[index]
        if len(envelope.samples):
            peaks[a] = np.max(np.abs(envelope.samples))
        if len(envelope.samples) > 1:
            slopes[a] = np.max(
                np.abs(np.diff(envelope.samples)) / np.diff(envelope.sample_ns)
            )
    gains = np.abs(table.tone_amplitude[row, :count])
    return gains * peaks, gains * slopes


def _steps(frame: CommonFrame, duration: float) -> int:
    return max(1, int(np.ceil(duration / frame.step_ns)))


def _bath_for_frame(frame: CommonFrame) -> SecularBathMap:
    return (
        frame.bath if frame.bath is not None else SecularBathMap.for_model(frame.model)
    )


def _transfer_split_terms(frame, peaks, slopes):
    """Return the grouped dressing scale and lab-basis Strang coefficient."""
    if not frame.model.coherence_groups:
        return 0.0, 0.0
    rates = _bath_for_frame(frame).split_rates(frame.model)
    if not rates.transfer:
        return 0.0, 0.0
    channels = frame.channels
    first, second = channels.first, channels.second
    paired = second >= 0
    gains, slopes = np.repeat(peaks, 2), np.repeat(slopes, 2)
    weights = gains[first].copy()
    derivatives = slopes[first].copy()
    derivatives[paired] = (
        slopes[first[paired]] * gains[second[paired]]
        + gains[first[paired]] * slopes[second[paired]]
    )
    weights[paired] *= gains[second[paired]]
    # Undo the carrier frame: each retained operator has a definite frame
    # charge, so its lab phase uses the original signed tone frequencies.
    signed = (
        2
        * np.pi
        * np.repeat(frame.frequencies_ghz, 2)
        * np.tile([1, -1], len(frame.ports))
    )
    angular = signed[first].copy()
    angular[paired] += signed[second[paired]]
    # A commutator's norm is at most twice its Hamiltonian's norm.
    norms = 4 * np.pi * np.linalg.norm(channels.operators, axis=(1, 2))
    drive = float(norms @ weights)
    derivative = float(norms @ (derivatives + np.abs(angular) * weights))
    return rates.transfer, rates.transfer_defect(drive, derivative)


def _admission(
    frame: CommonFrame, duration: float, peaks, slopes
) -> CommonFrameAdmission:
    steps = _steps(frame, duration)
    channels = frame.channels
    if channels.denominator_min <= 1e-10:
        return CommonFrameAdmission(False, "denominator", frame.step_ns, steps)
    signed_frequencies = np.repeat(frame.frequencies_ghz, 2) * np.tile(
        [1, -1], len(frame.ports)
    )
    model = frame.model
    transfer, split_defect = _transfer_split_terms(frame, peaks, slopes)
    gamma = common_frame_dressing_rate(model) + transfer
    eta, second, third, fourth, derivative, bath = remainder_estimates(
        (
            model.energies_ghz - model.energies_ghz[0],
            signed_frequencies,
            frame.remainder,
            frame.monomials,
            frame.degrees,
            channels.generators,
        ),
        peaks,
        slopes,
        duration,
        gamma,
    )
    if transfer:
        # Preserve the calibrated admission indicator at the base step. The
        # playback controller separately tests the actual density at each trial.
        bath += duration * (duration / steps) ** 2 * split_defect
    # Sum positive factorial terms by recurrence, avoiding separate powers or
    # factorials overflowing on strong rejected rows. Large eta rejects early.
    x = 2 * eta
    if not np.isfinite(x) or x > 100:
        tail = np.inf
    else:
        # Begin at order five, then bound all subsequent terms geometrically
        # after the ratio is below one. No fixed truncation loses the tail.
        order = 5
        slow_term, fast_term = x**4 / 24, x**4 / 30
        slow_tail, fast_tail = 0.0, 0.0
        while True:
            slow_tail += slow_term
            fast_tail += fast_term
            ratio = x / (order - 1)
            if ratio < 0.5 and max(slow_term, fast_term) < 1e-16:
                slow_tail += slow_term * ratio / (1 - ratio)
                fast_tail += fast_term * ratio / (1 - ratio)
                break
            slow_term *= x / order
            fast_term *= x * order / ((order - 1) * (order + 1))
            order += 1
        tail = float(
            2
            * np.pi
            * duration
            * np.sum(
                np.repeat(peaks, 2)
                * (frame.slow_norms * slow_tail + frame.fast_norms * fast_tail)
            )
        )
    coherent = second + third + fourth + tail + derivative
    reason = (
        "coherent"
        if not np.isfinite(coherent) or coherent > _COHERENT_LIMIT
        else "bath"
        if not np.isfinite(bath) or bath > _BATH_LIMIT
        else "accepted"
    )
    return CommonFrameAdmission(
        reason == "accepted",
        reason,
        frame.step_ns,
        steps,
        eta,
        second,
        third,
        fourth,
        tail,
        derivative,
        bath,
    )


def admit_common_frame(
    frame: CommonFrame, table: SegmentTable, row: int
) -> CommonFrameAdmission:
    """Assess one matching fixed-flux row without reading/evolving a density.

    frame must have been built for this row's model level, ports and carriers.
    Mismatches or continuous flux raise ValueError. Envelope peak/slope includes
    complex samples and held endpoints. Gains, duration and offsets remain row
    data; conservative full-envelope bounds also cover sliced pulses. Rejection
    never mutates the product or runs a fallback. Indicators are not rigorous
    certificates; see CommonFrameAdmission for their limitations.
    """
    _validate_row(frame, table, row)
    peaks, slopes = _row_bounds(frame, table, row)
    return _admission(
        with_guard_indicators(frame), float(table.duration_ns[row]), peaks, slopes
    )


def advance_common_frame(
    frame: CommonFrame, table: SegmentTable, row: int, state: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Advance a matching admitted row, returning a new secular-basis density.

    state is finite complex128 (M,M) in frame.model's basis at segment start.
    Inputs remain untouched. Reassesses current admission; rejected rows or
    invalid state shape/finiteness raise ValueError, never silently fall back.
    CF4 propagates explicit first/SW2 slow channels between exact secular bath
    half-steps. exp(S) endpoint dressing and the common-frame DC restoration
    preserve coherences. Knot-aware full-density step-doubling uses a 1e-3
    row-local entrywise allowance, not a global error certificate. Repeated
    minimum-step failure finishes the interval with the fixed solver without
    changing admission. No clipping, renormalization or thermal weighting.
    """
    _validate_row(frame, table, row)
    size = len(frame.model.energies_ghz)
    if (
        state.shape != (size, size)
        or state.dtype != np.complex128
        or not np.isfinite(state).all()
    ):
        raise ValueError(
            "common-frame state must be a finite complex128 model-sized matrix"
        )
    admission = admit_common_frame(frame, table, row)
    if not admission.accepted:
        raise ValueError(f"common-frame row rejected: {admission.reason}")
    return advance_common_frame_row(frame, table, row, state)


def _propagate_row(frame, args, control, rho, budget):
    """Split at every local envelope knot, including held-endpoint transitions.

    Segment events already bound the row. Knot-free intervals with exactly equal
    base steps share a dyadic bath bank within this row only. Neither banks nor
    accepted schedules survive the row. The base step never exceeds the
    admission's nominal step.
    """
    duration, steps = control
    _, _, offsets, times, _, counts = args
    knots = np.unique(
        np.concatenate(
            (
                [0.0, duration],
                *(times[a, :n] - offsets[a] for a, n in enumerate(counts)),
            )
        )
    )
    knots = knots[(knots >= 0) & (knots <= duration)]
    bath = _bath_for_frame(frame)
    dynamics = frame.channels, args, pack_entries(frame.channels)
    bath_banks: dict[float, tuple[LabBathStep, ...]] = {}
    for start, end in zip(knots[:-1], knots[1:], strict=True):
        interval = end - start
        interval_steps = max(1, int(np.ceil(interval / (duration / steps))))
        base = interval / interval_steps
        # Do not merge nearby steps: the unchanged float defines the exact bank.
        if base not in bath_banks:
            first = bath.driven_half_step(frame.model, base / 4, duration, budget)
            # Both bath branches use the same dyadic trial grid.
            bath_banks[base] = (
                first,
                *(
                    bath.driven_half_step(
                        frame.model, base / 4 * 2**index, duration, budget
                    )
                    for index in range(1, 7)
                ),
            )
        rho = adaptive(
            dynamics,
            (float(start), float(interval), interval_steps, duration),
            rho,
            bath_banks[base],
        )
    return rho


def advance_common_frame_row(
    frame: CommonFrame,
    table: SegmentTable,
    row: int,
    state: NDArray[np.complex128],
    *,
    budget: float | None = None,
) -> NDArray[np.complex128]:
    """Play SW2/CF4 for a matching fixed-flux row without reassessing admission.

    budget is the per-segment density allowance. None retains all transfer;
    otherwise the bath owner may omit negligible transfer over the entire row.
    """
    channels = frame.channels
    if channels.denominator_min <= 1e-10:
        raise ValueError("common-frame row has a singular SW denominator")
    args = _row_envelopes(frame, table, row)
    duration = float(table.duration_ns[row])

    def dress(time: float):
        z = amplitudes(time, args)
        generator = np.zeros_like(state)
        for a in range(len(z)):
            sign = 1 - 2 * (a % 2)
            frequency = (
                channels.frame[:, None]
                - channels.frame[None, :]
                + sign * frame.frequencies_ghz[a // 2]
            )
            generator += (
                channels.generators[a] * z[a] * np.exp(2j * np.pi * frequency * time)
            )
        return expm(generator)

    start, end = dress(0.0), dress(duration)
    result = _propagate_row(
        frame,
        args,
        (duration, _steps(frame, duration)),
        start @ state @ start.conj().T,
        budget,
    )
    result = end.conj().T @ result @ end
    phase = np.exp(-2j * np.pi * channels.frame * duration)
    return result * phase[:, None] * phase.conj()[None, :]
