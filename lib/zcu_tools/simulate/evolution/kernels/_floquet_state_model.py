"""Model-only Fourier data and bath-kick preparation for the k=0 state bound."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import svd

from ..secular import SecularModel
from ._floquet_frame import FramePorts, fourier_averages
from ._floquet_k0 import ModalData

Complex = NDArray[np.complex128]
Real = NDArray[np.float64]
PROBE_SIGNS = np.array([-1, 1])
PROBE_SIGNS.setflags(write=False)
SLOW_RATE = 0.1  # rad/ns; faster modes use the triangle bound, not the grid.


def trace_norm(vectors: Complex, size: int) -> Real:
    """Take matrix trace norms of row-major vectors shaped (..., size**2)."""
    return np.linalg.svd(
        vectors.reshape(*vectors.shape[:-1], size, size), compute_uv=False
    ).sum(axis=-1)


def commutator_norm(hamiltonians: Complex) -> Real:
    """Bound induced trace norm of -2πi[H, ·] for GHz matrices (..., M, M)."""
    return 4 * np.pi * np.linalg.norm(hamiltonians, ord=2, axis=(-2, -1))


def hs_bound(operators: Complex, size: int) -> Real:
    """Bound induced trace norms from above using Frobenius and 1/∞ norms."""
    absolute = np.abs(operators)
    return np.sqrt(size) * np.minimum(
        np.linalg.norm(operators, axis=(-2, -1)),
        np.sqrt(
            absolute.sum(axis=-2).max(axis=-1) * absolute.sum(axis=-1).max(axis=-1)
        ),
    )


def _induced(operator: Complex, size: int) -> float:
    hs = float(hs_bound(operator, size))
    if hs <= 1e-8:
        return hs
    choi = operator.reshape((size,) * 4).transpose(0, 2, 1, 3).reshape(operator.shape)
    u, singular, vh = svd(choi, full_matrices=False, check_finite=False)
    weight = np.sqrt(singular[:, None])
    left = (u.T * weight).reshape(-1, size)
    right = (vh * weight).reshape(-1, size)
    return min(
        hs,
        float(
            np.sqrt(
                np.linalg.norm(left.conj().T @ left, 2)
                * np.linalg.norm(right.conj().T @ right, 2)
            )
        ),
    )


@dataclass(frozen=True)
class FourierOmissions:
    """Compact sampled harmonics in physical coordinates; all omitted terms have a norm charge.

    bath holds (nonzero signed Stark index, Liouville operator per ns) pairs.
    bath_tail is the summed induced-norm bound of the other nonzero indices.
    probes is (harmonic, port, sign, M, M), in GHz per unit probe gain, with
    zero mode first. harmonics is its signed integer Stark index column.
    """

    bath: tuple[tuple[int, Complex], ...]
    bath_tail: float
    probes: Complex
    probe_norms: Real
    harmonics: NDArray[np.int64]


@dataclass(frozen=True)
class StateGrid:
    """Original rotation samples and cheap state-bound convergence inputs.

    samples owns the (phase, M, M) time-domain rotations. bath_nyquist is
    an induced-norm bound per ns, and probe_nyquist is per ns per probe gain
    in the compact frame port order.
    """

    samples: Complex
    bath_nyquist: float
    probe_nyquist: Real

    @property
    def nbytes(self) -> int:
        """Count the owned rotation and convergence arrays."""
        return self.samples.nbytes + self.probe_nyquist.nbytes

    def collect(
        self, model: SecularModel, stark_port: int, ports: FramePorts
    ) -> FourierOmissions:
        """Build compact harmonics using the same model and ports as the frame."""
        # Rebuild the FFT on demand rather than retaining the full Liouville
        # cube. The convergence check already used the original FFT.
        bath, x, y, _ = fourier_averages(
            model, self.samples, stark_port, ports, check_guard=False
        )
        return _collect_harmonics(bath, x, y)


def state_grid(samples: Complex, bath: Complex, x: Complex, y: Complex) -> StateGrid:
    """Copy the rotations and bound the coarse/fine grid difference.

    samples holds (phase, M, M) rotations. bath is the matching FFT in
    per ns; x/y are drive FFTs in GHz per gain, with shape (phase, port, M, M).
    FFT arrays are not retained.
    """
    # The Nyquist coefficient is the difference of the two grid means.
    nyquist = len(samples) // 2
    return StateGrid(
        samples.copy(),
        float(hs_bound(bath[nyquist], samples.shape[-1])),
        commutator_norm(x[nyquist]) + commutator_norm(y[nyquist]),
    )


def _collect_harmonics(bath: Complex, x: Complex, y: Complex) -> FourierOmissions:
    """Compact the construction FFTs (bath per ns, x/y in GHz) before they are released.

    All arrays use FFT order, with a common even sample count and x/y shaped
    (sample, port, M, M). The input arrays are not retained or modified.
    """
    count, _, size, _ = x.shape
    harmonics = np.rint(np.fft.fftfreq(count) * count).astype(np.int64)
    bounds = np.concatenate(
        [
            hs_bound(chunk, size)
            for chunk in np.array_split(bath[1:], max(1, count // 8))
        ]
    )
    keep = (np.abs(harmonics[1:]) <= 6) | (bounds > 5e-13)
    retained = tuple(
        (int(harmonics[i]), bath[i].copy()) for i in np.flatnonzero(keep) + 1
    )
    probes = (
        x[:, :, None] - 1j * PROBE_SIGNS[None, None, :, None, None] * y[:, :, None]
    ) / 2
    return FourierOmissions(
        retained,
        float(bounds[~keep].sum()),
        probes,
        commutator_norm(probes),
        harmonics,
    )


def _kick(
    terms: dict[int, Complex], modal: ModalData, omega: float, gap: float
) -> dict[int, Complex]:
    lam, modes, inverse, *_ = modal
    mode_gap = lam[None, :] - lam[:, None]
    result = {}
    for k, operator in terms.items():
        divisor = 1j * k * omega + mode_gap
        coefficients = inverse @ operator @ modes
        result[k] = (
            modes
            @ np.divide(
                coefficients,
                divisor,
                out=np.zeros_like(coefficients),
                where=np.abs(divisor) > gap,
            )
            @ inverse
        )
    return result


def _products(
    left: dict[int, Complex], right: dict[int, Complex]
) -> dict[int, Complex]:
    result: dict[int, Complex] = {}
    for k, a in left.items():
        for j, b in right.items():
            term = -(a @ b)
            if k + j in result:
                result[k + j] += term
            else:
                result[k + j] = term
    return result


@dataclass(frozen=True)
class BathActions:
    """An operator series and its precontracted modal actions for the path envelope.

    harmonics is (K,) signed Stark harmonics, including zero when present.
    operators is (K,M²,M²) in trace-vector coordinates. slow_actions contains
    (K,slow,M²) applications to the slow modes; all modes contribute to the
    (M²,) modal_norms, summed over harmonics. norm is the sum of induced bounds.
    """

    harmonics: NDArray[np.int64]
    operators: Complex
    slow_actions: Complex
    modal_norms: Real
    norm: float

    def at_phase(self, phase: float) -> Complex:
        """Sum the operator's Stark Fourier series at phase in radians."""
        return np.einsum(
            "k,kij->ij", np.exp(1j * self.harmonics * phase), self.operators
        )


def _actions(terms: dict[int, Complex], modal: ModalData, size: int) -> BathActions:
    lam, modes, *_ = modal
    operators = np.asarray(tuple(terms.values()), dtype=np.complex128).reshape(
        -1, len(lam), len(lam)
    )
    actions = (operators @ modes).transpose(0, 2, 1)
    return BathActions(
        np.asarray(tuple(terms), dtype=np.int64),
        operators,
        np.ascontiguousarray(actions[:, np.abs(lam.imag) <= SLOW_RATE]),
        trace_norm(actions, size).sum(axis=0),
        sum((_induced(operator, size) for operator in operators), 0.0),
    )


@dataclass(frozen=True)
class StateModel:
    """Density-independent input to the row bound, shared by one Stark frame.

    frequency and energies are in GHz. modal is the existing k=0 eigensystem
    and frame rotation. bath_zero is B0, kick and defect are Q and retained F_B,
    defect_tail bounds the discarded F_B terms. bath contains the B0+B series,
    bath_tail bounds its discarded harmonics. modal_init is the induced norm of
    VW-I, residuals contains column trace norms of L0V-VΛ, and mode_norms gives
    the trace norm of each mode. harmonics holds compact bath and probe inputs.
    """

    frequency: float
    energies: Real
    modal: ModalData
    bath_zero: Complex
    kick: BathActions
    defect: BathActions
    defect_tail: float
    bath: Complex
    bath_tail: float
    bath_norm: float
    zero_norm: float
    modal_init: float
    residuals: Real
    mode_norms: Real
    harmonics: FourierOmissions
    gap: float


def _bath_defect(
    bath: dict[int, Complex],
    kick: dict[int, Complex],
    base: Complex,
    omega: float,
    size: int,
) -> tuple[dict[int, Complex], float]:
    defect = _products(kick, bath)
    for k in bath.keys() | kick.keys():
        term = bath[k].copy() if k in bath else np.zeros_like(base)
        if k in kick:
            operator = kick[k]
            term += base @ operator - operator @ base - 1j * k * omega * operator
        if k in defect:
            defect[k] += term
        else:
            defect[k] = term
    tail = 0.0
    for k in list(defect):
        norm = float(hs_bound(defect[k], size))
        if norm <= 5e-13:
            tail += norm
            del defect[k]
    return defect, tail


def build_state_model(
    frequency: float,
    energies: Real,
    modal: ModalData,
    base: Complex,
    bath_zero: Complex,
    harmonics: FourierOmissions,
) -> StateModel:
    """Build Q, F_B and spectral bounds for one already validated Stark frame.

    frequency/energies use GHz; base=L0 and bath_zero=B0 use /ns. modal has
    the k=0 playback layout. All arrays are borrowed and not modified;
    construction failures propagate rather than turning into guard refusals.
    """
    omega = 2 * np.pi * frequency
    size = len(energies)
    # Keep the wider kick support and finer divisor cutoff for slower Stark
    # frames. Neither choice removes terms from the residual budget.
    order, gap = (6, 0.001) if frequency < 0.5 else (4, 0.01)
    bath_modes = dict(harmonics.bath)
    core = {k: operator for k, operator in bath_modes.items() if abs(k) <= order}
    first = _kick(core, modal, omega, gap)
    second = _kick(_products(first, core), modal, omega, gap)
    kick = {k: first[k] + second[k] if k in second else first[k] for k in first}
    kick.update((k, a) for k, a in second.items() if k not in first)
    operators, tail = _bath_defect(bath_modes, kick, base, omega, size)
    kick_actions = _actions(kick, modal, size)
    lam, modes, inverse, *_ = modal
    bath = np.stack((bath_zero, *bath_modes.values()))
    return StateModel(
        frequency,
        energies,
        modal,
        bath_zero,
        kick_actions,
        _actions(operators, modal, size),
        tail + (1 + kick_actions.norm) * harmonics.bath_tail,
        bath,
        harmonics.bath_tail,
        float(hs_bound(bath[1:], size).sum()) + harmonics.bath_tail,
        _induced(bath_zero, size),
        float(hs_bound(modes @ inverse - np.eye(len(lam)), size)),
        trace_norm((base @ modes - modes * lam).T, size),
        trace_norm(modes.T, size),
        harmonics,
        gap,
    )
