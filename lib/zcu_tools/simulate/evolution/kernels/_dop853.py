"""Reusable complex DOP853 and DP5(4) interval integration for Numba workers.

The explicit 8th-order tableau and embedded 5th/3rd-order estimators are
Hairer's DOP853 coefficients (also used by SciPy). Interval callers stop
exactly at each control/bath boundary and restart with a deterministic seed.
The dense variant retains the degree-seven extension for Hilbert propagators.
A fresh RHS evaluation at each boundary avoids stale derivatives.
Callback-taking helpers inline into kernel-owned compiled entry points. This
keeps process-specific dispatcher pointers out of those entry points' disk cache.
"""

from collections.abc import Callable
from typing import NamedTuple, TypeVar

import numpy as np
from numba import njit, types
from numpy.typing import NDArray

from ...compilation import warmup_njit

Context = TypeVar("Context")

# Numerical tableau: only the twelve integration stages are required.
_A = np.zeros((12, 12))
_A[1, :1] = ((0.05260015195876773),)
_A[2, :2] = ((0.0197250569845379), (0.0591751709536137))
_A[3, :3] = ((0.02958758547680685), (0.0), (0.08876275643042054))
_A[4, :4] = ((0.2413651341592667), (0.0), (-0.8845494793282861), (0.924834003261792))
_A[5, :5] = (
    (0.037037037037037035),
    (0.0),
    (0.0),
    (0.17082860872947386),
    (0.12546768756682242),
)
_A[6, :6] = (
    (0.037109375),
    (0.0),
    (0.0),
    (0.17025221101954405),
    (0.06021653898045596),
    (-0.017578125),
)
_A[7, :7] = (
    (0.03709200011850479),
    (0.0),
    (0.0),
    (0.17038392571223998),
    (0.10726203044637328),
    (-0.015319437748624402),
    (0.008273789163814023),
)
_A[8, :8] = (
    (0.6241109587160757),
    (0.0),
    (0.0),
    (-3.3608926294469414),
    (-0.868219346841726),
    (27.59209969944671),
    (20.154067550477894),
    (-43.48988418106996),
)
_A[9, :9] = (
    (0.47766253643826434),
    (0.0),
    (0.0),
    (-2.4881146199716677),
    (-0.590290826836843),
    (21.230051448181193),
    (15.279233632882423),
    (-33.28821096898486),
    (-0.020331201708508627),
)
_A[10, :10] = (
    (-0.9371424300859873),
    (0.0),
    (0.0),
    (5.186372428844064),
    (1.0914373489967295),
    (-8.149787010746927),
    (-18.52006565999696),
    (22.739487099350505),
    (2.4936055526796523),
    (-3.0467644718982196),
)
_A[11, :11] = (
    (2.273310147516538),
    (0.0),
    (0.0),
    (-10.53449546673725),
    (-2.0008720582248625),
    (-17.9589318631188),
    (27.94888452941996),
    (-2.8589982771350235),
    (-8.87285693353063),
    (12.360567175794303),
    (0.6433927460157636),
)
_B = np.array(
    [
        0.054293734116568765,
        0.0,
        0.0,
        0.0,
        0.0,
        4.450312892752409,
        1.8915178993145003,
        -5.801203960010585,
        0.3111643669578199,
        -0.1521609496625161,
        0.20136540080403034,
        0.04471061572777259,
    ]
)
_C = np.array(
    [
        0.0,
        0.05260015195876773,
        0.0789002279381516,
        0.1183503419072274,
        0.2816496580927726,
        0.3333333333333333,
        0.25,
        0.3076923076923077,
        0.6512820512820513,
        0.6,
        0.8571428571428571,
        1.0,
    ]
)
_E3 = np.array(
    [
        -0.18980075407240762,
        0.0,
        0.0,
        0.0,
        0.0,
        4.450312892752409,
        1.8915178993145003,
        -5.801203960010585,
        -0.4226823213237919,
        -0.1521609496625161,
        0.20136540080403034,
        0.02265179219836082,
    ]
)
_E5 = np.array(
    [
        0.01312004499419488,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.2251564463762044,
        -0.4957589496572502,
        1.6643771824549864,
        -0.35032884874997366,
        0.3341791187130175,
        0.08192320648511571,
        -0.022355307863886294,
    ]
)


# Dormand–Prince 5(4): six stages for the fifth-order update, then one
# derivative at that candidate for the embedded fourth-order error.
_DP54_A = np.zeros((6, 6))
_DP54_A[1, :1] = (1 / 5,)
_DP54_A[2, :2] = (3 / 40, 9 / 40)
_DP54_A[3, :3] = (44 / 45, -56 / 15, 32 / 9)
_DP54_A[4, :4] = (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729)
_DP54_A[5, :5] = (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656)
_DP54_B = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
_DP54_C = np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0])
_DP54_ERROR = np.r_[_DP54_B, 0.0] - np.array(
    [5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]
)

ROW_INITIAL_STEP_NS = 0.1
STEP_SAFETY = 0.9
STEP_MIN_FACTOR = 0.2
STEP_MAX_FACTOR = 10.0
STEP_ERROR_EXPONENT = -1 / 8
DP54_ERROR_EXPONENT = -1 / 5
# The spike did not cover a tighter budget, where DOP853 can be cheaper.
DP54_MIN_BUDGET = 1e-3
# Dividing both local tolerances by three kept all six spike cells below 1e-3.
DP54_TOLERANCE_DIVISOR = 3.0
ENDPOINT_ATTEMPT_LIMIT = 10_000_000
ERROR_NORM_BLEND = 0.01


def endpoint_coefficients(*, dp54: bool = False) -> dict[str, NDArray[np.float64]]:
    """Copy the selected tableau and its embedded error weights.

    DP5(4) includes the seventh RHS at the fifth-order candidate. DOP853
    supplies both error vectors for its combined 5th/3rd error estimate.
    """
    if dp54:
        return {
            "A": np.vstack((_DP54_A, _DP54_B)),
            "B": np.r_[_DP54_B, 0.0],
            "C": np.r_[_DP54_C, 1.0],
            "E5": _DP54_ERROR.copy(),
        }
    return {
        name: values.copy()
        for name, values in (("A", _A), ("B", _B), ("C", _C), ("E5", _E5), ("E3", _E3))
    }


def endpoint_stage_count(*, dp54: bool) -> int:
    """Return the number of derivatives stored for one selected endpoint step."""
    return len(_DP54_ERROR) if dp54 else len(_B)


class Tolerances(NamedTuple):
    """Local errors, ns step ceiling and optional bare-phase allowance.

    phase_budget is a positive rad allowance used by the density chain runner
    to tighten lab-frame row controls. Infinity disables that extra control.
    norm_size=0 uses state.size. A compressed exact-zero support may
    supply its original dimension, preserving the dense RMS error denominator.
    Removing identically zero errors must not change adaptive step selection.
    All fields are explicit: Numba does not reliably materialize NamedTuple
    defaults when a compiled caller constructs a shortened positional tuple.
    """

    rtol: float
    atol: float
    max_step: float
    phase_budget: float
    norm_size: int


TOLERANCES_TYPE = types.NamedTuple(
    (types.float64, types.float64, types.float64, types.float64, types.int64),
    Tolerances,
)


def tolerances(budget: float) -> Tolerances:
    """Return budget-scaled local controls with no fixed time ceiling.

    Relative and absolute errors scale together with the population budget.
    These empirical margins leave room for interval composition, not a global
    error bound. The density chain stops at active sampled-control knots so a
    narrow feature cannot hide between stages of a large accepted step.
    """
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("DOP853 budget must be positive and finite")
    # s=.03 passes the 3-tone isolated-feature budget=1e-8 case; .04 fails it.
    scale = 0.03
    return Tolerances(
        min(1e-4, budget * scale), min(1e-6, budget * scale * 0.01), np.inf, np.inf, 0
    )


class Workspace(NamedTuple):
    """Mutable complex128 buffers owned by one integration call or worker.

    stages is (12,N), one flat derivative per tableau stage. intermediate is
    (N,), the current stage input. current and candidate are distinct (N,)
    state buffers swapped after acceptance. N matches the flat input size.
    Concurrent integrations must never borrow the same workspace.
    """

    stages: NDArray[np.complex128]
    intermediate: NDArray[np.complex128]
    current: NDArray[np.complex128]
    candidate: NDArray[np.complex128]


@warmup_njit("(complex128[::1],)", nogil=True)
def make_workspace(state: NDArray[np.complex128]) -> Workspace:
    """Allocate uninitialized buffers matching a flat complex128 state."""
    return Workspace(
        np.empty((12, state.size), dtype=np.complex128),
        np.empty_like(state),
        np.empty_like(state),
        np.empty_like(state),
    )


# Keep native njit: the specialization depends on the compiled RHS callable.
@njit(nogil=True, cache=True, inline="always")
def _trial_into(rhs, context, state, time_step, buffers, tableau):
    """Complete a trial with stages[0] already set to the start derivative."""
    time, step = time_step
    stages, intermediate, candidate = buffers
    a, b, c = tableau
    for stage in range(1, len(b)):
        intermediate[:] = state
        for previous in range(stage):
            weight = step * a[stage, previous]
            if weight != 0:
                for index in range(state.size):
                    intermediate[index] += weight * stages[previous, index]
        stages[stage] = rhs(time + c[stage] * step, intermediate, context)
    candidate[:] = state
    for stage in range(len(b)):
        weight = step * b[stage]
        if weight != 0:
            for index in range(state.size):
                candidate[index] += weight * stages[stage, index]


# Keep native njit: the specialization depends on the compiled RHS callable.
@njit(nogil=True, cache=True, inline="always")
def _trial(rhs, context, state, time, step):
    # Dense integration retains its allocating trial and extension ownership.
    stages = np.empty((12, state.size), dtype=np.complex128)
    intermediate = np.empty_like(state)
    candidate = np.empty_like(state)
    stages[0] = rhs(time, state, context)
    _trial_into(
        rhs,
        context,
        state,
        (time, step),
        (stages, intermediate, candidate),
        (_A, _B, _C),
    )
    return candidate, stages


@warmup_njit(
    "(complex128[:, ::1], complex128[::1], complex128[::1], float64, TOLERANCES_TYPE)",
    nogil=True,
)
def _error_norm(stages, state, candidate, step, controls):
    norm_size = controls.norm_size
    if norm_size == 0:
        norm_size = state.size
    fifth_norm = 0.0
    third_norm = 0.0
    for index in range(state.size):
        scale = controls.atol + controls.rtol * max(
            abs(state[index]), abs(candidate[index])
        )
        fifth = 0j
        third = 0j
        for stage in range(12):
            fifth += _E5[stage] * stages[stage, index]
            third += _E3[stage] * stages[stage, index]
        fifth_norm += abs(fifth / scale) ** 2
        third_norm += abs(third / scale) ** 2
    if fifth_norm == 0 and third_norm == 0:
        return 0.0
    return (
        step
        * fifth_norm
        / np.sqrt((fifth_norm + ERROR_NORM_BLEND * third_norm) * norm_size)
    )


@warmup_njit(
    "(complex128[:, ::1], complex128[::1], complex128[::1], float64, TOLERANCES_TYPE)",
    nogil=True,
)
def _dp54_error_norm(stages, state, candidate, step, controls):
    norm_size = controls.norm_size or state.size
    squared_error = 0.0
    for index in range(state.size):
        scale = controls.atol + controls.rtol * max(
            abs(state[index]), abs(candidate[index])
        )
        error = 0j
        for stage in range(len(_DP54_ERROR)):
            error += _DP54_ERROR[stage] * stages[stage, index]
        squared_error += abs(error / scale) ** 2
    return step * np.sqrt(squared_error / norm_size)


class IntervalStep(NamedTuple):
    """One interval's duration and initial step in ns, plus its tableau choice.

    duration_ns is nonnegative. seed_ns is positive. use_dp54 selects the
    fifth-order Dormand–Prince pair rather than DOP853.
    """

    duration_ns: float
    seed_ns: float
    use_dp54: bool


# Keep native njit: the specialization depends on the compiled RHS callable.
@njit(nogil=True, cache=True, inline="always")
def integrate(
    rhs: Callable[[float, NDArray[np.complex128], Context], NDArray[np.complex128]],
    context: Context,
    state: NDArray[np.complex128],
    duration_ns: float,
    controls: Tolerances,
    first_step: float,
) -> NDArray[np.complex128]:
    """Integrate one smooth interval and return its final state.

    rhs(time_ns, flat_state, context) is a numba-compiled autonomous context
    callback, with time local to this interval. state is a complex128 vector;
    it is not mutated. controls.norm_size can preserve a compressed support's
    original RMS error dimension; omitted exact zeros still count in the dense
    denominator. This does not change rtol/atol or other callers' controls.
    duration_ns is nonnegative. first_step is positive ns,
    capped by max_step; no accepted-step history is returned. Zero duration
    preserves the state. No derivative is reused across
    calls, so controls and bath can jump at boundaries. RuntimeError signals
    nonfinite derivatives/errors, step underflow or exhausted iterations.
    """
    if duration_ns == 0:
        return state
    workspace = make_workspace(state)
    workspace.current[:] = state
    return integrate_workspace(
        rhs, context, IntervalStep(duration_ns, first_step, False), controls, workspace
    )


# Keep native njit: the specialization depends on the compiled RHS callable.
@njit(nogil=True, cache=True, inline="always")
def integrate_workspace(
    rhs: Callable[[float, NDArray[np.complex128], Context], NDArray[np.complex128]],
    context: Context,
    interval: IntervalStep,
    controls: Tolerances,
    workspace: Workspace,
    dp54_endpoint_rhs: Callable[
        [NDArray[np.complex128], Context], NDArray[np.complex128]
    ]
    | None = None,
) -> NDArray[np.complex128]:
    """Integrate with caller-owned buffers and the same contract as integrate.

    interval supplies the local time range, seed and tableau choice; controls
    supplies that method's tolerances.

    rhs(time_ns, flat_state, context) uses interval-local ns and complex128
    input/output. Load the input into workspace.current before each call.
    The returned vector aliases a workspace buffer until its next use. Callers
    must store endpoints before reusing it for another row. Interval boundaries
    reset the controller and derivative; only storage survives between calls.

    For DP5(4), pass dp54_endpoint_rhs to reuse the start derivative on
    retries and the accepted endpoint derivative on the next step. Stage six
    must leave the drive Hamiltonian and rotation phases for t + h in context.
    Immediately afterwards, dp54_endpoint_rhs(candidate, context) must return
    the same derivative as rhs(t + h, candidate, context) using those buffers,
    not the stage-six derivative. It must not change the drive or phases.
    With None, or for DOP853, every stage calls rhs.
    """
    duration_ns, first_step, use_dp54 = interval
    state = workspace.current
    candidate = workspace.candidate
    reuse_start_derivative = use_dp54 and dp54_endpoint_rhs is not None
    tableau = (_DP54_A, _DP54_B, _DP54_C) if use_dp54 else (_A, _B, _C)
    exponent = DP54_ERROR_EXPONENT if use_dp54 else STEP_ERROR_EXPONENT
    time = 0.0
    step = min(first_step, controls.max_step)
    rejected = False
    attempts = 0
    while time < duration_ns:
        attempts += 1
        step = min(step, controls.max_step, duration_ns - time)
        if attempts > ENDPOINT_ATTEMPT_LIMIT or step <= 0 or time + step == time:
            raise RuntimeError("DOP853 step underflow or iteration limit")
        if not reuse_start_derivative or attempts == 1:
            workspace.stages[0] = rhs(time, state, context)
        _trial_into(
            rhs,
            context,
            state,
            (time, step),
            (workspace.stages, workspace.intermediate, candidate),
            tableau,
        )
        if use_dp54:
            # Stages six and seven share t + h, not the density.
            if dp54_endpoint_rhs is not None:
                workspace.stages[len(_DP54_B)] = dp54_endpoint_rhs(candidate, context)
            else:
                workspace.stages[len(_DP54_B)] = rhs(time + step, candidate, context)
            error = _dp54_error_norm(workspace.stages, state, candidate, step, controls)
        else:
            error = _error_norm(workspace.stages, state, candidate, step, controls)
        if not np.isfinite(error) or not _finite(candidate):
            raise RuntimeError("DOP853 nonfinite solution or error estimate")
        if error <= 1:
            state, candidate = candidate, state
            time += step
            # A retry keeps stage zero; only acceptance advances the start.
            if reuse_start_derivative and time < duration_ns:
                workspace.stages[0] = workspace.stages[len(_DP54_B)]
            factor = (
                STEP_MAX_FACTOR
                if error == 0
                else min(STEP_MAX_FACTOR, STEP_SAFETY * error**exponent)
            )
            if rejected:
                factor = min(1.0, factor)
            step *= factor
            rejected = False
        else:
            step *= max(STEP_MIN_FACTOR, STEP_SAFETY * error**exponent)
            rejected = True
    return state


@warmup_njit("(complex128[::1],)", nogil=True)
def _finite(state):
    finite = True
    for value in state:
        finite = np.isfinite(value) and finite
    return finite


# Extra stages and weights for the degree-seven continuous extension.
_A_EXTRA = np.array(
    [
        [
            0.056167502283047954,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.25350021021662483,
            -0.2462390374708025,
            -0.12419142326381637,
            0.15329179827876568,
            0.00820105229563469,
            0.007567897660545699,
            -0.008298,
            0.0,
            0.0,
            0.0,
        ],
        [
            0.03183464816350214,
            0.0,
            0.0,
            0.0,
            0.0,
            0.028300909672366776,
            0.053541988307438566,
            -0.05492374857139099,
            0.0,
            0.0,
            -0.00010834732869724932,
            0.0003825710908356584,
            -0.00034046500868740456,
            0.1413124436746325,
            0.0,
            0.0,
        ],
        [
            -0.42889630158379194,
            0.0,
            0.0,
            0.0,
            0.0,
            -4.697621415361164,
            7.683421196062599,
            4.06898981839711,
            0.3567271874552811,
            0.0,
            0.0,
            0.0,
            -0.0013990241651590145,
            2.9475147891527724,
            -9.15095847217987,
            0.0,
        ],
    ]
)

_C_EXTRA = np.array([0.1, 0.2, 0.7777777777777778])

_D = np.array(
    [
        [
            -8.428938276109013,
            0.0,
            0.0,
            0.0,
            0.0,
            0.5667149535193777,
            -3.0689499459498917,
            2.38466765651207,
            2.117034582445028,
            -0.871391583777973,
            2.2404374302607883,
            0.6315787787694688,
            -0.08899033645133331,
            18.148505520854727,
            -9.194632392478356,
            -4.436036387594894,
        ],
        [
            10.427508642579134,
            0.0,
            0.0,
            0.0,
            0.0,
            242.28349177525817,
            165.20045171727028,
            -374.5467547226902,
            -22.113666853125306,
            7.733432668472264,
            -30.674084731089398,
            -9.332130526430229,
            15.697238121770845,
            -31.139403219565178,
            -9.35292435884448,
            35.81684148639408,
        ],
        [
            19.985053242002433,
            0.0,
            0.0,
            0.0,
            0.0,
            -387.0373087493518,
            -189.17813819516758,
            527.8081592054236,
            -11.57390253995963,
            6.8812326946963,
            -1.0006050966910838,
            0.7777137798053443,
            -2.778205752353508,
            -60.19669523126412,
            84.32040550667716,
            11.99229113618279,
        ],
        [
            -25.69393346270375,
            0.0,
            0.0,
            0.0,
            0.0,
            -154.18974869023643,
            -231.5293791760455,
            357.6391179106141,
            93.40532418362432,
            -37.45832313645163,
            104.0996495089623,
            29.8402934266605,
            -43.53345659001114,
            96.32455395918828,
            -39.17726167561544,
            -149.72683625798564,
        ],
    ]
)


# Keep native njit: the specialization depends on the compiled RHS callable.
@njit(nogil=True, cache=True, inline="always")
def _dense_step(rhs, context, state, trial, time, step):
    """Build an accepted step polynomial with fused, nonzero weighted sums."""
    candidate, stages = trial
    extended = np.empty((16, state.size), dtype=np.complex128)
    extended[:12] = stages
    extended[12] = rhs(time + step, candidate, context)
    for stage in range(13, 16):
        intermediate = state.copy()
        for previous in range(stage):
            weight = step * _A_EXTRA[stage - 13, previous]
            if weight != 0:
                for index in range(state.size):
                    intermediate[index] += weight * extended[previous, index]
        extended[stage] = rhs(time + _C_EXTRA[stage - 13] * step, intermediate, context)
    dense = np.empty((8, state.size), dtype=np.complex128)
    dense[0] = state
    delta = candidate - state
    dense[1] = delta
    dense[2] = step * extended[0] - delta
    dense[3] = 2 * delta - step * (extended[12] + extended[0])
    for degree in range(4):
        dense[degree + 4] = 0.0
        for stage in range(16):
            weight = step * _D[degree, stage]
            if weight != 0:
                for index in range(state.size):
                    dense[degree + 4, index] += weight * extended[stage, index]
    if not np.isfinite(dense).all():
        raise RuntimeError("DOP853 dense nonfinite polynomial")
    return dense


# Keep native njit: the specialization depends on the compiled RHS callable.
@njit(nogil=True, cache=True, inline="always")
def integrate_dense(
    rhs: Callable[[float, NDArray[np.complex128], Context], NDArray[np.complex128]],
    context: Context,
    state: NDArray[np.complex128],
    duration: float,
    controls: Tolerances,
) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
    """Integrate an interval and retain only finite accepted-step polynomials.

    Each polynomial stores its left state followed by seven nested coefficients.
    The same 8(5,3) step acceptance and degree-seven extension as DOP853 are used.
    All stages, error estimates and dense construction run without the GIL.
    Failed steps are discarded; nonfinite output or step exhaustion raises.
    """
    time = 0.0
    step = controls.max_step
    times = [0.0]
    coefficients = []
    rejected = False
    attempts = 0
    while time < duration:
        attempts += 1
        step = min(step, controls.max_step, duration - time)
        if attempts > 10000000 or step <= 0 or time + step == time:
            raise RuntimeError("DOP853 dense step underflow or iteration limit")
        candidate, stages = _trial(rhs, context, state, time, step)
        error = _error_norm(stages, state, candidate, step, controls)
        if not np.isfinite(error) or not np.isfinite(candidate).all():
            raise RuntimeError("DOP853 dense nonfinite solution or error estimate")
        if error <= 1:
            dense = _dense_step(rhs, context, state, (candidate, stages), time, step)
            coefficients.append(dense)
            time += step
            times.append(time)
            state = candidate
            factor = 10.0 if error == 0 else min(10.0, 0.9 * error ** (-1 / 8))
            if rejected:
                factor = min(1.0, factor)
            step *= factor
            rejected = False
        else:
            step *= max(0.2, 0.9 * error ** (-1 / 8))
            rejected = True
    packed = np.empty((len(coefficients), 8, state.size), dtype=np.complex128)
    for index in range(len(coefficients)):
        packed[index] = coefficients[index]
    return np.array(times), packed, state
