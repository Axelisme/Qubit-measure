"""Sample the Stark frame and transform its secular bath and drives."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.fft import fft
from scipy.integrate import solve_ivp
from scipy.linalg import schur
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

from ..secular import SecularModel
from ._secular import secular_bath_ode

Real = NDArray[np.float64]
Complex = NDArray[np.complex128]


@dataclass(frozen=True)
class FramePorts:
    """Physical port prefix plus only the virtual ports used by this frame."""

    physical_count: int
    virtual: tuple[int, ...]

    def index(self, port: int) -> int:
        """Translate one model port into its compact frame column."""
        return (
            port
            if port < self.physical_count
            else self.physical_count + self.virtual.index(port)
        )

    def remap(self, parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        """Translate the final port column in k=0 parameters, without mutation."""
        virtual = parameters[:, -1] >= self.physical_count
        if not virtual.any():
            return parameters
        ports = parameters[virtual, -1].astype(np.int64)
        frame_ports = np.asarray(self.virtual, dtype=np.int64)
        indices = np.searchsorted(frame_ports, ports)
        if np.any(indices == len(frame_ports)) or np.any(frame_ports[indices] != ports):
            raise ValueError(
                "Floquet probe port was not in the complete frame inventory"
            )
        result = parameters.copy()
        result[virtual, -1] = self.physical_count + indices
        return result


def frame_samples(
    model: SecularModel, row: tuple[int, float, float], count: int
) -> tuple[Real, Complex, float, float]:
    """Return extended-zone energies, periodic rotations, residual and bare overlap.

    Row is (Stark port, positive GHz carrier, signed gain); count is the phase
    grid size. Rotations exclude the repeated endpoint. The unitary/periodic
    residual is the maximum entrywise endpoint defect. Failed integration raises
    RuntimeError; this function does not decide admission.
    """
    port, frequency, amplitude = row
    size = len(model.energies_ghz)
    drive = model.drives[port]
    period = 1 / frequency

    def rhs(time, flat):
        phase = 2 * np.pi * frequency * time
        h = np.diag(model.energies_ghz) + amplitude * (
            np.cos(phase) * drive.in_phase_ghz + np.sin(phase) * drive.quadrature_ghz
        )
        return (-2j * np.pi * h @ flat.reshape(size, size)).ravel()

    times = np.linspace(0, period, count + 1)
    solution = solve_ivp(
        rhs,
        (0, period),
        np.eye(size, dtype=complex).ravel(),
        method="DOP853",
        rtol=2e-12,
        atol=2e-14,
        t_eval=times,
        max_step=period / count,
    )
    if not solution.success:
        raise RuntimeError(f"Floquet period integration failed: {solution.message}")
    final = solution.y[:, -1].reshape(size, size)
    decomposition = schur(final, output="complex")
    triangular = np.asarray(decomposition[0], dtype=np.complex128)
    vectors = np.asarray(decomposition[1], dtype=np.complex128)
    _, assignment = linear_sum_assignment(-(np.abs(vectors) ** 2))
    vectors = vectors[:, assignment]
    energies = -np.angle(np.diag(triangular)[assignment]) / (2 * np.pi * period)
    energies += np.round((model.energies_ghz - energies) / frequency) * frequency
    rotations = np.array(
        [
            solution.y[:, j].reshape(size, size)
            @ (vectors * np.exp(2j * np.pi * energies * t))
            for j, t in enumerate(times)
        ]
    )
    residual = max(
        float(np.max(abs(final.conj().T @ final - np.eye(size)))),
        float(np.max(abs(rotations[-1] - vectors))),
    )
    overlap = float(np.min(abs(np.diag(vectors)) ** 2))
    return energies, rotations[:-1], residual, overlap


def _fourier_averages(samples: NDArray[np.complex128], *, check_guard: bool):
    """Return all harmonics and the even-sample zero mode.

    The array is overwritten by its transform; callers must not reuse samples.
    """
    count = len(samples)
    # The coarse zero mode is the mean of every other sample, so it needs no
    # transform. Compute it before the in-place full transform.
    coarse_zero = samples[::2].sum(axis=0) / (count // 2) if check_guard else None
    fourier = np.asarray(
        fft(samples, axis=0, overwrite_x=True, workers=1), dtype=np.complex128
    )
    fourier /= count
    return fourier, coarse_zero


def fourier_averages(
    model: SecularModel,
    rotations: NDArray[np.complex128],
    stark_port: int,
    ports: FramePorts,
    *,
    check_guard: bool,
) -> tuple[Complex, Complex, Complex, Real]:
    """Return FFT-ordered bath and probe harmonics and zero-mode error rates.

    Rotations are (phase, M, M) from frame_samples. Bath is per ns, and x/y
    probe matrices are GHz per gain in the compact FramePorts order. If
    check_guard is False the convergence array is empty. Inputs are borrowed
    without mutation; FFT temporaries and returned arrays are owned locally.
    """
    count, size, _ = rotations.shape
    # ADR-0078: take all three secular terms from the common bath owner so
    # k=0, retained sidebands and the live-state guard sample the same bath.
    bath_ode = secular_bath_ode(model, include_transfer=True)
    gamma = bath_ode.coherence_decay
    # Q already contains all the diagonal population loss.
    np.fill_diagonal(gamma, 0.0)
    transfer = None
    if bath_ode.transfer_coefficient.size:
        # Compress only the basis rows touched by the sparse transfer.
        active, slots = np.unique(
            np.concatenate((bath_ode.transfer_target, bath_ode.transfer_source)),
            return_inverse=True,
        )
        target, source = np.split(slots, [bath_ode.transfer_target.size])
        transfer = (
            *np.divmod(active, size),
            csr_matrix(
                (bath_ode.transfer_coefficient, (target, source)),
                shape=(active.size, active.size),
            ),
        )
    baths = np.empty((count, size * size, size * size), dtype=np.complex128)
    drives = model.drives[: ports.physical_count] + tuple(
        model.drives[p] for p in ports.virtual
    )
    xs = np.zeros((count, len(drives), size, size), dtype=np.complex128)
    ys = np.zeros_like(xs)
    active_x = [
        (p, d.in_phase_ghz) for p, d in enumerate(drives) if np.any(d.in_phase_ghz)
    ]
    active_y = [
        (p, d.quadrature_ghz) for p, d in enumerate(drives) if np.any(d.quadrature_ghz)
    ]
    for index, rotation in enumerate(rotations):
        adjoint = rotation.conj().T
        # pairs[i,a,c] = conj(R[i,a])*R[i,c] contracts Q and coherence
        # decay without a full Liouville basis transform. The Q term already
        # has (a,b,c,d) order. Decay starts in (a,c,b,d) order.
        pairs = (rotation.conj()[:, :, None] * rotation[:, None, :]).reshape(
            size, size * size
        )
        decay = (pairs.T @ gamma @ pairs.conj()).reshape((size,) * 4)
        population = (pairs.T @ bath_ode.population_generator @ pairs.conj()).reshape(
            (size,) * 4
        )
        baths[index] = (population - decay.transpose(0, 2, 1, 3)).reshape(
            size * size, size * size
        )
        if transfer is not None:
            rows, cols, coefficients = transfer
            # An active lab coherence (i,j) contributes conj(R[i,a])*R[j,b]
            # to row-major (a,b) in the Stark frame. Source factors are conjugate.
            basis = (rotation[rows, :, None].conj() * rotation[cols, None, :]).reshape(
                rows.size, size * size
            )
            baths[index] += basis.T @ (coefficients @ basis.conj())
        for port, matrix in active_x:
            xs[index, port] = adjoint @ matrix @ rotation
        for port, matrix in active_y:
            ys[index, port] = adjoint @ matrix @ rotation
    bath, coarse_bath = _fourier_averages(baths, check_guard=check_guard)
    del baths
    x, coarse_x = _fourier_averages(xs, check_guard=check_guard)
    y, coarse_y = _fourier_averages(ys, check_guard=check_guard)
    if coarse_bath is None or coarse_x is None or coarse_y is None:
        return bath, x, y, np.empty(0)
    errors = np.maximum(
        np.max(abs(x[0] - coarse_x), axis=(1, 2)),
        np.max(abs(y[0] - coarse_y), axis=(1, 2)),
    )
    # The shared bound covers all physical ports and the Stark port. A virtual
    # probe adds only its own error, leaving other rows' admission unchanged.
    common_error = np.max(
        errors[: ports.physical_count], initial=errors[ports.index(stark_port)]
    )
    convergence = np.maximum(
        errors, max(np.linalg.norm(bath[0] - coarse_bath, 2), common_error)
    )
    return bath, x, y, convergence
