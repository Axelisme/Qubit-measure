"""Bounded Levenberg–Marquardt for the fixed-weight readout chain."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .failure import AnalysisFailed

type _Real = NDArray[np.float64]
type _Residual = Callable[[_Real], _Real]

DEC_TOL = 0.01
_MAX_ITERATIONS = 100
_FACE_TOL = 1e-12


@dataclass
class _LocalModel:
    """Linearized residual in scaled displacement coordinates."""

    jac: _Real
    residual: _Real
    low: _Real
    high: _Real
    held: NDArray[np.bool_]

    def decrement(self) -> float:
        face = self.jac[:, ~self.held]
        # The undamped step on the current face is not clipped at future
        # bounds. Clipping it can falsely claim convergence near a bound.
        ls_step = np.linalg.lstsq(face, self.residual, rcond=1e-11)[0]
        projected = face @ ls_step
        return float(projected @ projected)

    def step(self, mu: float) -> _Real:
        gradient = self.jac.T @ self.residual
        hessian = self.jac.T @ self.jac
        damped = hessian + mu * np.diag(np.diag(hessian))
        displacement = np.zeros_like(gradient)
        held = self.held.copy()
        while np.any(~held):
            free = ~held
            displacement[free] = np.linalg.lstsq(
                damped[np.ix_(free, free)],
                -(gradient[free] + damped[np.ix_(free, held)] @ displacement[held]),
                rcond=None,
            )[0]
            clipped = np.clip(displacement, self.low, self.high)
            newly_held = free & (displacement != clipped)
            if not np.any(newly_held):
                break
            displacement[newly_held] = clipped[newly_held]
            held |= newly_held
        return displacement


@dataclass(frozen=True)
class LmResult:
    """Best accepted point, squared whitened residual, and last decrement."""

    point: _Real
    cost: float
    decrement: float


def _active_face(
    point: _Real, lower: _Real, upper: _Real, gradient: _Real
) -> NDArray[np.bool_]:
    return ((point <= lower + _FACE_TOL) & (gradient > 0.0)) | (
        (point >= upper - _FACE_TOL) & (gradient < 0.0)
    )


def _trial_cost(residual: _Residual, trial: _Real) -> tuple[float, _Real] | None:
    try:
        r = residual(trial)
    except (ValueError, np.linalg.LinAlgError):
        # A feasible box step need not define a stationary physical chain.
        return None
    cost = float(r @ r)
    return (cost, r) if np.isfinite(cost) else None


def _search(
    model: _LocalModel,
    current: _Real,
    scale: _Real,
    residual: _Residual,
    mu: float,
    box: tuple[_Real, _Real],
) -> tuple[_Real, float, _Real, float] | None:
    cost = float(model.residual @ model.residual)
    grow = 2.0
    for _ in range(30):
        delta = model.step(mu)
        candidate = np.clip(current + delta / scale, *box)
        trial = _trial_cost(residual, candidate)
        # Linearized reduction in ||r||², without the damping penalty.
        change = model.jac @ ((candidate - current) * scale)
        predicted = -float(change @ (2.0 * model.residual + change))
        if trial is not None and predicted > 0.0:
            next_cost, next_residual = trial
            gain = (cost - next_cost) / predicted
            if gain > 0.0:
                # Nielsen damping update; a better local model lowers mu.
                factor = (
                    1.0 / 3.0
                    if gain >= 1.0
                    else max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3)
                )
                return candidate, next_cost, next_residual, max(mu * factor, 1e-15)
        mu *= grow
        grow *= 2.0
    return None


def solve_lm(
    residual: _Residual, jacobian: _Residual, start: _Real, lower: _Real, upper: _Real
) -> LmResult:
    """Optimize movable parameters; fixed parameters are absent from the box."""
    point = start
    r = residual(point)
    cost = float(r @ r)
    if not np.isfinite(cost):
        raise AnalysisFailed("The initial N90 residual has no finite squared norm.")
    mu = 1e-3
    for iteration in range(_MAX_ITERATIONS + 1):
        jac = jacobian(point)
        norms = np.linalg.norm(jac, axis=0)
        scale = np.where(norms > 0.0, norms, 1.0)
        local = _LocalModel(
            jac / scale,
            r,
            (lower - point) * scale,
            (upper - point) * scale,
            _active_face(point, lower, upper, jac.T @ r),
        )
        dec = local.decrement()
        if dec < DEC_TOL or iteration == _MAX_ITERATIONS:
            return LmResult(point, cost, dec)
        accepted = _search(local, point, scale, residual, mu, (lower, upper))
        if accepted is None:
            return LmResult(point, cost, dec)
        point, cost, r, mu = accepted
    raise AssertionError("LM did not return after its final iteration.")
