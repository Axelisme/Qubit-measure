"""Secular models and quantized flux in ns/GHz, independent of model builders."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from math import isclose, isfinite
from struct import pack
from threading import Lock
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from ..baths import CoherenceGroup as CoherenceGroup
from ..baths import CoherenceLine as CoherenceLine
from ._validation import density, hermitian, integers, owned, ragged, shape
from .routing_history import RoutingHistory

if TYPE_CHECKING:
    from .kernels._secular import SecularBathMap

FluxLevel = tuple[int, ...]
"""One integer per loop: flux = round DC + level * 1e-3 Phi0.

The all-zero tuple denotes the DC model. Tuple order is supplied by the model
builder (F1, C, F2 for FTF).
"""


@dataclass(frozen=True, eq=False)
class SegmentShift:
    """Constant segment correction in the physical flux model's state order.

    start_ns, end_ns: finite absolute ns, 0 <= start < end. TimelineBatch
        requires an exact final segment span; adjacent spans may touch, not
        overlap. Missing spans are zero, not a hold of the previous shift.
    energy_shift_ghz: finite float64 (M,), additive energy/h in cycles/ns.
    dephasing_per_ns: nonnegative symmetric float64 (M,M), zero diagonal,
        additive coherence-pair decay in ns^-1, without another 2*pi.
    Arrays own immutable copies. No basis rotation or state reordering occurs.
    Engine.evolve reports inversions of adjacent state energies without changing
    state order. For cavity-drive Stark shifts an inversion marks results outside
    the dispersive model's validity. Equal adjacent energies do not invert.
    Shape must match the source model there. Invalid inputs raise
    ValueError before numerical work. Complete positivity is caller-owned.
    """

    start_ns: float
    end_ns: float
    energy_shift_ghz: NDArray[np.float64]
    dephasing_per_ns: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not (
            np.isfinite(self.start_ns)
            and np.isfinite(self.end_ns)
            and 0 <= self.start_ns < self.end_ns
        ):
            raise ValueError("shift span must be finite with 0 <= start < end")
        energy = owned(self.energy_shift_ghz, np.float64, "energy shift")
        if energy.ndim != 1 or not len(energy):
            raise ValueError("energy shift must have shape (states,)")
        gamma = owned(self.dephasing_per_ns, np.float64, "shift dephasing")
        shape(gamma, (len(energy), len(energy)), "shift dephasing")
        if np.any(gamma < 0) or np.any(np.diag(gamma) != 0):
            raise ValueError("shift dephasing must be nonnegative with zero diagonal")
        if not np.allclose(gamma, gamma.T, rtol=0, atol=1e-10):
            raise ValueError("shift dephasing must be symmetric")
        object.__setattr__(self, "energy_shift_ghz", energy)
        object.__setattr__(self, "dephasing_per_ns", gamma)

    @property
    def content(self) -> bytes:
        """Stable rate/energy content fingerprint; span is not model identity."""
        digest = sha256()
        digest.update(str(self.energy_shift_ghz.shape).encode())
        digest.update(self.energy_shift_ghz.tobytes())
        digest.update(self.dephasing_per_ns.tobytes())
        return digest.hexdigest().encode()


@dataclass(frozen=True)
class ModelIdentity:
    """Internal model identity: physical flux and independent shift content."""

    physical_flux: FluxLevel
    shift_content: bytes = b""


@dataclass(frozen=True)
class StarkOrderInversion:
    """One reversed adjacent state pair in a shifted segment.

    states: zero-based physical model indices, in unshifted energy order.
    point: caller's TimelineBatch point index. span_ns: absolute start/end in ns.
    max_shift_difference_ghz: unshifted gap, the largest lower-minus-upper
        Stark shift difference that leaves the pair in order.
    shift_difference_ghz: applied lower-minus-upper Stark shift difference.
    """

    states: tuple[int, int]
    point: int
    span_ns: tuple[float, float]
    max_shift_difference_ghz: float
    shift_difference_ghz: float


@dataclass(frozen=True)
class SecularDrive:
    """One port's Hermitian H/h quadratures in its model's eigenbasis.

    name: nonempty unique port name, matched by DriveTrack.port.
    in_phase_ghz, quadrature_ghz: complex128 (M,M), GHz per unit real/imaginary
        envelope; H_drive/h = Re(z)*X + Im(z)*Y, with no hidden 1/2.
    Arrays own read-only copies.

    Raises:
        ValueError: message names the invalid shape or Hermitian condition.
    """

    name: str
    in_phase_ghz: NDArray[np.complex128]
    quadrature_ghz: NDArray[np.complex128]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("drive requires a port name")
        x = hermitian(self.in_phase_ghz, "in-phase drive")
        y = hermitian(self.quadrature_ghz, "quadrature drive")
        shape(y, x.shape, "quadrature drive")
        object.__setattr__(self, "in_phase_ghz", x)
        object.__setattr__(self, "quadrature_ghz", y)


def _coherence_line(line: object, size: int, label: str) -> CoherenceLine:
    if not isinstance(line, tuple) or len(line) != 3:
        raise ValueError(f"{label} must be (target, source, amplitude)")
    target, source, amplitude = line
    for index in (target, source):
        if (
            isinstance(index, bool)
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < size
        ):
            raise ValueError(f"{label} indices must be integers in [0, {size})")
    if target == source:
        raise ValueError(f"{label} must connect off-diagonal states")
    if not isinstance(amplitude, (int, float, complex, np.number)):
        raise ValueError(f"{label} amplitude must be a finite complex number")
    try:
        value = complex(amplitude)
    except OverflowError as exc:
        raise ValueError(f"{label} amplitude must be finite") from exc
    if not (isfinite(value.real) and isfinite(value.imag)):
        raise ValueError(f"{label} amplitude must be finite")
    return int(target), int(source), value


def validate_coherence_groups(
    groups: object, rates: NDArray[np.float64]
) -> tuple[CoherenceGroup, ...]:
    """Normalize group tuples against the square total directional rate matrix.

    Return tuples of built-in ints and complex values. Raise ValueError naming
    the first malformed group/line, repeated endpoint or rate over-allocation.
    """
    if not isinstance(groups, tuple):
        raise ValueError("coherence_groups must be a tuple of groups")
    if not groups:
        return ()
    validated: list[CoherenceGroup] = []
    assigned: dict[tuple[int, int], float] = {}
    for group_index, group in enumerate(groups):
        label = f"coherence_groups group {group_index}"
        if not isinstance(group, tuple) or len(group) < 2:
            raise ValueError(f"{label} must be a tuple of at least two lines")
        sources, targets = set(), set()
        lines: list[CoherenceLine] = []
        for index, line in enumerate(group):
            name = f"{label} line {index}"
            target, source, amplitude = _coherence_line(line, len(rates), name)
            if source in sources or target in targets:
                endpoint = "source" if source in sources else "target"
                raise ValueError(f"{name} repeats a {endpoint} in its group")
            sources.add(source)
            targets.add(target)
            pair = (target, source)
            power = amplitude.real * amplitude.real + amplitude.imag * amplitude.imag
            total = assigned.get(pair, 0.0) + power
            limit = float(rates[pair])
            # sqrt(rate) followed by squaring can round above the supplied rate.
            if total > limit and not isclose(
                total, limit, rel_tol=8 * np.finfo(float).eps
            ):
                raise ValueError(f"{name} exceeds the total rate for {pair}")
            assigned[pair] = total
            lines.append((target, source, amplitude))
        validated.append(tuple(lines))
    return tuple(validated)


@dataclass(frozen=True)
class SecularModel:
    """One flux level's Lindblad model, in its own H0 eigenbasis.

    level: quantized flux, one integer per loop; zero is round DC.
    identity: caller's nonempty namespace for the level and its secular model
        data. Shifted models append the correction fingerprint. Use
        content_identity to distinguish explicit collapse operators or groups.
    energies_ghz: float64 (M,), H0/h eigenvalues in cycles/ns. A physical
        model must be ascending. ModelSource.shifted_model keeps the physical
        indices even when its corrected energies no longer ascend.
    eigenvectors: complex128 (M,M) unitary columns in fixed DC coordinates;
        overlap from basis b to a is V_a.conj().T @ V_b.
    drives: uniquely named ports in this eigenbasis, all of dimension M.
    rates_per_ns: nonnegative float64 (M,M), R[target,source], zero diagonal;
        population generator is R - diag(R.sum(axis=0)).
    dephasing_per_ns: nonnegative symmetric float64 (M,M), zero diagonal.
    collapse_operators: optional full Lindblad matrices L (M,M) in this same
        eigenbasis, in ns**(-1/2). Applied in addition to the secular bath.
    coherence_groups: optional tuple of common-bath jumps. Each group is a
        tuple of at least two (target, source, complex amplitude) lines with
        distinct sources and distinct targets. State indices are zero-based
        and each line is off-diagonal in this energy basis. Amplitudes are
        finite and in ns**(-1/2). Their squared magnitudes already count toward
        R; the sum across groups for any direction cannot exceed its total R.
    The secular contribution to dρ[i,j]/dt (i != j) is
    -((R.sum(0)[i]+R.sum(0)[j])/2 + dephasing[i,j])*ρ[i,j], plus
    a*conj(b)*ρ[s,u] for every ordered pair of distinct lines (i,s,a) and
    (j,u,b) in a group. `kernels._secular` owns the mapping. Groups do not
    change the population generator.
    Arrays own read-only copies. Shape, ordering, Hermiticity or unitary errors
    raise ValueError (matrix absolute tolerance 1e-10). Secular applicability
    and complete positivity of pure dephasing remain the builder's contract.

    Raises:
        ValueError: message names shape, finite data, ascending energies,
        unitary vectors, nonnegative rates, zero diagonal, symmetric
        dephasing, or the invalid coherence group and line.
    """

    level: FluxLevel
    identity: str
    energies_ghz: NDArray[np.float64]
    eigenvectors: NDArray[np.complex128]
    drives: tuple[SecularDrive, ...]
    rates_per_ns: NDArray[np.float64]
    dephasing_per_ns: NDArray[np.float64]

    collapse_operators: tuple[NDArray[np.complex128], ...] = ()
    coherence_groups: tuple[CoherenceGroup, ...] = ()

    _requires_ascending_energies: ClassVar[bool] = True

    def __post_init__(self) -> None:
        energies = owned(self.energies_ghz, np.float64, "energies")
        if (
            energies.ndim != 1
            or not len(energies)
            or (self._requires_ascending_energies and np.any(np.diff(energies) < 0))
        ):
            raise ValueError("energies must be a nonempty ascending vector")
        if not self.identity or not self.level:
            raise ValueError("model requires an identity and flux level")
        size = len(energies)
        vectors = owned(self.eigenvectors, np.complex128, "eigenvectors")
        shape(vectors, (size, size), "eigenvectors")
        if not np.allclose(
            vectors.conj().T @ vectors, np.eye(size), rtol=0, atol=1e-10
        ):
            raise ValueError("eigenvectors must be unitary")
        if len({drive.name for drive in self.drives}) != len(self.drives):
            raise ValueError("drive names must be unique")
        for drive in self.drives:
            shape(drive.in_phase_ghz, (size, size), "drive")
        rates = owned(self.rates_per_ns, np.float64, "rates")
        gamma = owned(self.dephasing_per_ns, np.float64, "dephasing")
        for name, matrix in (("rates", rates), ("dephasing", gamma)):
            shape(matrix, (size, size), name)
            if np.any(matrix < 0) or np.any(np.diag(matrix) != 0):
                raise ValueError(f"{name} must be nonnegative with zero diagonal")
        if not np.allclose(gamma, gamma.T, rtol=0, atol=1e-10):
            raise ValueError("dephasing must be symmetric")
        collapse = tuple(
            owned(matrix, np.complex128, "collapse operator")
            for matrix in self.collapse_operators
        )
        for matrix in collapse:
            shape(matrix, (size, size), "collapse operator")
        object.__setattr__(self, "collapse_operators", collapse)
        groups = validate_coherence_groups(self.coherence_groups, rates)
        object.__setattr__(self, "coherence_groups", groups)
        for name, value in (
            ("energies_ghz", energies),
            ("eigenvectors", vectors),
            ("rates_per_ns", rates),
            ("dephasing_per_ns", gamma),
        ):
            object.__setattr__(self, name, value)

    @cached_property
    def content_identity(self) -> str:
        """Return the Engine model key, including explicit jumps and group lines.

        With neither addition this equals identity. A shifted model's identity
        already includes the registered correction fingerprint. The frozen
        codec stores identity, explicit jump matrices and group lines separately.
        """
        identity = self.identity
        if self.collapse_operators:
            digest = sha256()
            for jump in self.collapse_operators:
                digest.update(jump.astype("<c16", copy=False).tobytes())
            identity = (
                f"{identity}:collapse:{len(self.energies_ghz)}:{digest.hexdigest()}"
            )
        if self.coherence_groups:
            digest = sha256()
            for group in self.coherence_groups:
                digest.update(pack("<Q", len(group)))
                for target, source, amplitude in group:
                    digest.update(
                        pack("<QQdd", target, source, amplitude.real, amplitude.imag)
                    )
            identity = f"{identity}:coherence_groups:{digest.hexdigest()}"
        return identity


class _ShiftedSecularModel(SecularModel):
    """A segment correction can change gaps but keeps the physical basis order."""

    _requires_ascending_energies = False

    @classmethod
    def from_shift(
        cls, model: SecularModel, shift: SegmentShift, content: bytes
    ) -> "_ShiftedSecularModel":
        """Validate the corrected arrays and share the physical model's other data."""
        size = len(model.energies_ghz)
        shape(shift.energy_shift_ghz, (size,), "energy shift")
        shape(shift.dephasing_per_ns, (size, size), "shift dephasing")
        energies = owned(
            model.energies_ghz + shift.energy_shift_ghz, np.float64, "energies"
        )
        gamma = owned(
            model.dephasing_per_ns + shift.dephasing_per_ns, np.float64, "dephasing"
        )
        if np.any(gamma < 0) or np.any(np.diag(gamma) != 0):
            raise ValueError("dephasing must be nonnegative with zero diagonal")
        if not np.allclose(gamma, gamma.T, rtol=0, atol=1e-10):
            raise ValueError("dephasing must be symmetric")

        # Only the two arrays above changed. The normal dataclass initializer
        # would copy and validate the other, already immutable fields again.
        shifted = object.__new__(cls)
        for name in (
            "level",
            "eigenvectors",
            "drives",
            "rates_per_ns",
            "collapse_operators",
            "coherence_groups",
        ):
            object.__setattr__(shifted, name, getattr(model, name))
        object.__setattr__(
            shifted, "identity", model.identity + ":shift:" + content.decode()
        )
        object.__setattr__(shifted, "energies_ghz", energies)
        object.__setattr__(shifted, "dephasing_per_ns", gamma)
        return shifted


@dataclass(frozen=True)
class FluxSchedule:
    """Per-point piecewise-constant flux, in batch point order.

    offsets: int64 (points+1,), strictly increasing from zero to total;
        point p occupies offsets[p]:offsets[p+1], at least one segment.
    start_ns: float64 (total,), strictly increasing within each point,
        beginning at 0. A segment extends until the next start or readout.
    level: int64 (total,loops), quantized FluxLevel of every segment;
        an inactive point has one segment at zero level.
    Arrays own read-only copies.

    Raises:
        ValueError: message names offsets for invalid spans, increase for
        unordered sample times, or shape for incompatible flux arrays.
    """

    offsets: NDArray[np.int64]
    start_ns: NDArray[np.float64]
    level: NDArray[np.int64]

    def __post_init__(self) -> None:
        offsets = integers(self.offsets, "flux offsets")
        starts = owned(self.start_ns, np.float64, "flux starts")
        levels = integers(self.level, "flux levels")
        ragged(offsets, starts)
        if levels.ndim != 2 or levels.shape[0] != len(starts) or levels.shape[1] == 0:
            raise ValueError("flux levels must have shape (total, loops)")
        if np.any(starts[offsets[:-1]] != 0):
            raise ValueError("first flux segment must start at zero")
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "start_ns", starts)
        object.__setattr__(self, "level", levels)


@dataclass(frozen=True)
class FluxTerm:
    """One g(flux[loop])*matrix contribution in fixed DC coordinates.

    loop: nonnegative index into the builder's flux vector.
    kind: g is cos(2*pi*f), sin(2*pi*f), cos(pi*f), or sin(pi*f), respectively.
    matrix: Hermitian complex128 (M,M) H/h in GHz, owned/read-only.
    Raises:
        ValueError: message names invalid loop/function or Hermitian matrix.
    """

    loop: int
    kind: Literal["cos_2pi", "sin_2pi", "cos_pi", "sin_pi"]
    matrix: NDArray[np.complex128]

    def __post_init__(self) -> None:
        if self.loop < 0 or self.kind not in ("cos_2pi", "sin_2pi", "cos_pi", "sin_pi"):
            raise ValueError("invalid flux term loop or function")
        object.__setattr__(self, "matrix", hermitian(self.matrix, "flux term"))


@dataclass(frozen=True)
class FluxExpansion:
    """Exact H(flux)/h = static + sum(g_k(flux[loop_k])*terms[k].matrix).

    static: Hermitian complex128 (M,M) GHz in fixed DC coordinates,
        copied/read-only. terms: tuple of FluxTerm of the same dimension.
    Raises:
        ValueError: message names incompatible shape or Hermitian matrix.
    """

    static: NDArray[np.complex128]
    terms: tuple[FluxTerm, ...]

    def __post_init__(self) -> None:
        static = hermitian(self.static, "static flux Hamiltonian")
        for term in self.terms:
            shape(term.matrix, static.shape, "flux term")
        object.__setattr__(self, "static", static)


@dataclass(frozen=True)
class FluxWaveform:
    """Filtered flux samples on a DAC grid, ragged in batch point order.

    offsets: int64 (points+1,), increasing from zero to total, no empty point.
    time_ns: float64 (total,), nonnegative and increasing inside each point.
    flux: float64 (total,loops), absolute reduced flux in Phi0, not level
        offsets. Consumers interpolate linearly between samples.
    Arrays own read-only copies.

    Raises:
        ValueError: message names offsets for invalid spans, increase for
        unordered sample times, or shape for incompatible flux arrays.
    """

    offsets: NDArray[np.int64]
    time_ns: NDArray[np.float64]
    flux: NDArray[np.float64]

    def __post_init__(self) -> None:
        offsets = integers(self.offsets, "waveform offsets")
        times = owned(self.time_ns, np.float64, "waveform times")
        flux = owned(self.flux, np.float64, "waveform flux")
        ragged(offsets, times)
        if flux.ndim != 2 or flux.shape[0] != len(times) or flux.shape[1] == 0:
            raise ValueError("waveform flux must have shape (total, loops)")
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "time_ns", times)
        object.__setattr__(self, "flux", flux)


class ModelSource:
    """Round-local, thread-safe model cache owned by the numerical engine API.

    initial_density: complex128 (M,M) initial density in the DC eigenbasis;
        owned/read-only, Hermitian and positive with trace one (atol 1e-8).
    build: pure callable supplied by the model package; returns a SecularModel
        for each requested level. It owns physics/device-limit validation.
    expansion: optional exact fixed-coordinate flux Hamiltonian expansion.
    slow_envelope_segments_per_period: strict positive integer subdivisions per
        carrier period for midpoint plateau propagation, default 20. Immutable
        numerical policy; invalid values raise ValueError at construction.
    history: optional caller-owned RoutingHistory borrowed without clearing on
        close. None creates a source-owned history, cleared by close. Acquires
        sharing a history must serialize, even across sources and Engines.
    Construction rejects invalid density with ValueError. No density is passed
    to build; preparing a kernel must not inspect initial_density.
    """

    def __init__(
        self,
        initial_density: NDArray[np.complex128],
        build: Callable[[FluxLevel], SecularModel],
        expansion: FluxExpansion | None = None,
        *,
        slow_envelope_segments_per_period: int = 20,
        history: RoutingHistory | None = None,
    ) -> None:
        if (
            type(slow_envelope_segments_per_period) is not int
            or slow_envelope_segments_per_period < 1
        ):
            raise ValueError(
                "slow_envelope segments per period must be a positive integer"
            )
        self._slow_envelope_segments_per_period = slow_envelope_segments_per_period
        self._initial_density = density(initial_density)
        self._build = build
        self._history = RoutingHistory() if history is None else history
        self._owns_history = history is None
        self._expansion = expansion
        self._models: dict[FluxLevel, SecularModel] = {}
        self._secular_baths: dict[FluxLevel, SecularBathMap] = {}
        self._shift_models: dict[ModelIdentity, SecularModel] = {}
        self._shifts: dict[bytes, SegmentShift] = {}
        self._lock = Lock()

    @property
    def history(self) -> RoutingHistory:
        """Return the routing owner used by dispatch and Engine.reuse.

        The reference cannot be replaced. A supplied history is borrowed;
        otherwise close() clears the source-owned history. This query cannot fail.
        """
        return self._history

    @property
    def initial_density(self) -> NDArray[np.complex128]:
        """Read-only initial density, complex128 (M,M) in the DC eigenbasis."""
        return self._initial_density

    @property
    def slow_envelope_segments_per_period(self) -> int:
        """Read-only positive midpoint subdivisions per carrier period, default 20."""
        return self._slow_envelope_segments_per_period

    def model(self, level: FluxLevel) -> SecularModel:
        """Build once per level, serializing cache access and builds across threads.

        Builder errors propagate unchanged and are not cached. The builder must
        not recursively call this same source while holding its build lock.
        """
        with self._lock:
            return self._model_locked(level)

    def _model_locked(self, level: FluxLevel) -> SecularModel:
        if level not in self._models:
            self._models[level] = self._build(level)
        return self._models[level]

    def secular_bath(
        self, level: FluxLevel, build: Callable[[SecularModel], "SecularBathMap"]
    ) -> "SecularBathMap":
        """Return the kernel owner's immutable bath data for a physical level.

        Use the same bath builder on all calls. It receives the unshifted model
        and runs at most once successfully per level until close(). Access and
        construction serialize; the builder must not call back into this source.
        Builder errors propagate unchanged and the failed bath is not cached.
        """
        with self._lock:
            if level not in self._secular_baths:
                self._secular_baths[level] = build(self._model_locked(level))
            return self._secular_baths[level]

    def register_shift(self, shift: SegmentShift) -> bytes:
        """Register a correction and return its span-independent content bytes.

        shift: validated SegmentShift with additive energy/h in GHz, shape (M,),
            and coherence-pair dephasing in ns^-1, shape (M,M), in the physical
            model's state order. Compatibility with a model is checked only
            when shifted_model resolves it; registration does not build models.

        Returns shift.content, fingerprinting the correction arrays, not their
        start/end span. Equal content keeps the first registration and any
        cached shifted models. Even zero correction arrays have nonempty
        content; b'' is reserved by shifted_model for the unshifted model.
        Registration and model caches persist until close(), which clears them.
        Register again before resolving nonempty content after close().
        """
        content = shift.content
        with self._lock:
            self._shifts.setdefault(content, shift)
        return content

    def shifted_model(self, level: FluxLevel, content: bytes = b"") -> SecularModel:
        """Return the physical model with a registered energy/dephasing correction.

        level: physical FluxLevel in the builder's loop order, with one integer
            per loop; flux = round DC + level * 1e-3 Phi0. The all-zero tuple
            selects the DC model.
        content: bytes returned by register_shift on this source since its last
            close(). The default b'' returns model(level) unchanged and needs no
            registration. Nonempty content must be registered, even if all
            correction values are zero. The registered span is ignored here.

        Adds the registered GHz energies and ns^-1 coherence-pair dephasing to
        model(level) and includes content in the returned model's identity.
        The returned model shares the physical model's immutable eigenvectors,
        drives, transition rates, collapse operators and coherence groups.
        Its physical level and the source's initial_density stay unchanged.
        The shifted Bohr frequencies do not trigger regrouping. No state
        reordering or basis rotation occurs.
        Successful shifted models are cached per (level, content), with
        serialized cache access. close() clears this cache and registrations.

        Builder errors propagate unchanged, before content lookup. Unregistered
        nonempty content raises KeyError. Incompatible correction/model shapes
        or invalid resulting data raise ValueError. The shifted energies need
        not be ascending. Failed shifted models are not cached; the physical
        model may be cached.
        """
        model = self.model(level)
        if not content:
            return model
        identity = ModelIdentity(level, content)
        with self._lock:
            if identity not in self._shift_models:
                self._shift_models[identity] = _ShiftedSecularModel.from_shift(
                    model, self._shifts[content], content
                )
            return self._shift_models[identity]

    def close(self) -> None:
        """Release model and bath caches and owned history; reusable after closing.

        A borrowed history is unchanged. An owned history is cleared and its
        old preparations become ineligible for reuse until evolved again.
        Immutable builder/initial inputs remain valid. Call only after all work
        sharing this source drains. Repeated close leaves caches and owned
        history empty.
        """
        with self._lock:
            self._models.clear()
            self._secular_baths.clear()
            self._shift_models.clear()
            self._shifts.clear()
            if self._owns_history:
                self.history.clear()

    def flux_expansion(self) -> FluxExpansion:
        """Return the exact supplied expansion, or raise ValueError if absent."""
        if self._expansion is None:
            raise ValueError("model source has no flux expansion")
        return self._expansion
