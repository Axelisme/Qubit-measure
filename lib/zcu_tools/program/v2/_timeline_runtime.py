"""Runtime cycle emission plans with correlated compile-time time expressions."""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from weakref import ref

import numpy as np
from qick.asm_v2 import AsmInst, Macro, QickParam, WriteReg

from ._timeline_axis import CycleAxis, CycleProducer, TimeVariable
from ._timeline_bounds import CycleBounds, bounds
from ._timeline_expression import (
    TimeAbs,
    TimeChoicePlan,
    TimeExpression,
    add_time,
    author_time_source,
    ceiled_time,
    choose_time,
    cycle_axis,
    difference_limits,
    evaluate_time,
    expression_axes,
    expression_limits,
    known_time_point,
    plan_time_choice,
    point_time,
    projected_expression_bounds,
    scale_time,
    select_time,
    shifted_time,
    substitute_time,
    unbounded_time,
)
from .macro.write_reg import WriteRegOp, fits_literal
from .modules.util import get_fclk
from .resources import TimeOperand
from .table_param import (
    CycleTable,
    TableParam,
    TableRawParam,
    add_unrounded_us,
    adds_unrounded,
)


def ceil_tick(ticks: float) -> int:
    """Ceil cycles, snapping near integers with rel=1e-12 and abs=1e-10."""
    nearest = round(ticks)
    return (
        nearest
        if math.isclose(ticks, nearest, rel_tol=1e-12, abs_tol=1e-10)
        else math.ceil(ticks)
    )


@dataclass(frozen=True)
class NativeLength:
    """Resolved generator length in us and its fabric clock in MHz.

    value retains QICK's native rounded start and truncated sweep steps. clock
    identifies the integer length lattice before any tProc conversion.
    """

    value: float | QickParam
    clock: float


def ceil_table(prog, value: TableParam) -> TableParam:
    """Return a us table aligned up to tProc cycles at each point."""
    clock = get_fclk(prog)
    return TableParam(value.loop, [ceil_tick(v * clock) / clock for v in value.values])


def align_end(
    prog, value: float | QickParam, native: NativeLength | None = None
) -> "Time":
    """Ceil a resolved aggregate in us at every native sweep point.

    Call only at an aggregate or placement boundary during preprocessing.
    Scalars and exact integer-affine sweeps remain static. Explicit tables
    ceil pointwise without taking a register. Non-affine native lengths use k=8 upper fixed-point conversion, retaining the aggregate tail.
    native identifies the original integer lattice, not an already rounded end.
    """

    if isinstance(value, TableParam):
        return prog._timeline_book.math.capture(ceil_table(prog, value))
    cycles = value * get_fclk(prog)
    if not isinstance(cycles, QickParam) or not cycles.is_sweep():
        scalar = cycles.start if isinstance(cycles, QickParam) else cycles
        return ceil_tick(scalar) / get_fclk(prog)
    missing = cycles.spans.keys() - prog.loop_dict.keys()
    if missing:
        raise ValueError(
            f"{sorted(missing)}: missing native sweep axis for timeline end"
        )
    axes = {
        name: count for name, count in prog.loop_dict.items() if name in cycles.spans
    }
    if native is not None and isinstance(native.value, QickParam):
        ratio = Fraction(str(get_fclk(prog))) / Fraction(str(native.clock))
        steps = (
            Fraction(round(span * native.clock), prog.loop_dict[axis] - 1) * ratio
            for axis, span in native.value.spans.items()
            if prog.loop_dict[axis] > 1
        )
        if any(step.denominator != 1 for step in steps):
            # A few sampled ceils can look affine by coincidence. The runtime
            # consumer still owes the same upper conversion at every length.
            return prog._timeline_book.math.native_end(value, native)
    points = np.asarray(cycles.to_array(axes), dtype=float)
    rounded = np.array([ceil_tick(float(point)) for point in points.flat]).reshape(
        points.shape
    )
    start = int(rounded.flat[0])
    spans: dict[str, int] = {}
    for dimension, (axis, count) in enumerate(axes.items()):
        origin = [0] * rounded.ndim
        if count > 1:
            origin[dimension] = 1
            spans[axis] = (int(rounded[tuple(origin)]) - start) * (count - 1)
    affine = QickParam(start, spans)
    if np.array_equal(rounded, affine.to_array(axes, all_loops=True)):
        return step_time(prog, affine / get_fclk(prog))
    if native is None:
        raise ValueError("runtime cross-grid time requires generator/ADC conversion")
    return prog._timeline_book.math.native_end(value, native)


def placement_time(prog, value: float | QickParam) -> float | QickParam:
    """Ceil scalar placement; author sweeps retain native start/step quantization."""
    if isinstance(value, QickParam) and value.is_sweep():
        return step_time(prog, value)
    scalar = value.start if isinstance(value, QickParam) else value
    return ceil_tick(scalar * get_fclk(prog)) / get_fclk(prog)


def step_time(prog, value: float | QickParam) -> float | QickParam:
    if isinstance(value, TableParam):
        raw = prog.us2cycles(value)
        raw.to_steps(prog.loop_dict)
        return TableParam(
            value.loop,
            [ceil_tick(v * get_fclk(prog)) / get_fclk(prog) for v in value.values],
        )
    if not isinstance(value, QickParam):
        return value
    missing = value.spans.keys() - prog.loop_dict.keys()
    if missing:
        raise ValueError(f"{sorted(missing)}: missing native sweep axis")
    # Use QICK public conversion/rounding APIs, never inspect raw sweep internals.
    param = QickParam(value.start, value.spans.copy())
    prog.us2cycles(param)
    rounded = param.get_rounded(loop_counts=prog.loop_dict)
    axes = expression_axes(parameter_expression(prog, rounded))
    if not axes:
        return rounded.start
    return QickParam(
        rounded.start,
        {name: span for name, span in rounded.spans.items() if name in axes},
    )


@dataclass(frozen=True)
class DeferredCoverage:
    """Proof that adding cycles to an aggregate covers one physical boundary.

    boundary identifies the same emission's physical end; it is never read as a
    timing operand. cycles is a nonnegative conservative debt in tProc ticks.
    Captured selection and raw paired posts establish it before any propagation.
    """

    boundary: "Time"
    cycles: int


@dataclass(frozen=True)
class NativeTail:
    """Unrounded generator timestamp for a native follower.

    elapsed is a table in us. For an independent origin, rounded is the
    portion already included in the channel end, also in us. Subtracting
    it avoids keeping the origin register live. None means elapsed already
    includes the start on the same axis.
    """

    rounded: TableParam | None
    elapsed: TableParam

    def nearest(self, prog) -> TableParam:
        """Return the accumulated duration rounded once to tProc cycles in us."""
        return prog.us2cycles(self.elapsed) / get_fclk(prog)

    def extend(self, length: float | QickParam) -> "NativeTail | None":
        """Add the resolved length in us, or return None for another sweep axis.

        Unequal table sizes on one loop raise ValueError.
        """
        if not adds_unrounded(self.elapsed, length):
            return None
        return NativeTail(self.rounded, add_unrounded_us(self.elapsed, length))


@dataclass(frozen=True, init=False)
class RuntimeEnd:
    """A captured cycle register and its immutable proof expression.

    storage is a register, or a CycleTable that has none yet. Only a placed end
    has register and offset; RuntimeMath.place and cycles return one.
    register names runtime storage; offset is a literal cycle displacement from
    that storage, not another register. expression describes the complete value
    independently of later writes. minimum/maximum always derive from expression
    using the common source-range rule, including overflow and max decisions.
    None marks an unavailable endpoint. covers lists ends proven no later than
    this value. deferred records physical boundaries covered after an additional
    nonnegative advance; negative operations and reference debits drop it.

    storage accepts a QICK register name for a zero-offset operand, an
    existing storage/displacement pair, or a table. expression is authoritative;
    copying a value must retain it rather than a register name. table retains
    the source for table arithmetic. native preserves the physical generator
    timestamp before rounding; register placement changes neither.
    Final ends must be nonnegative; arithmetic intermediates may be signed32.
    """

    storage: TimeOperand | CycleTable
    # Original us at each point, before native rounding. Not part of operand identity.
    table: TableParam | None = field(compare=False)
    native: NativeTail | None = field(compare=False)
    covers: tuple["Time", ...]
    deferred: tuple[DeferredCoverage, ...]
    expression: TimeExpression

    def __init__(
        self,
        storage: str | TimeOperand | CycleTable,
        *,
        expression: TimeExpression,
        covers: tuple["Time", ...] = (),
        deferred: tuple[DeferredCoverage, ...] = (),
        table: TableParam | None = None,
        native: NativeTail | None = None,
    ) -> None:
        if isinstance(storage, str):
            storage = TimeOperand(storage)
        object.__setattr__(self, "native", native)
        object.__setattr__(self, "storage", storage)
        object.__setattr__(self, "table", table)
        object.__setattr__(self, "covers", covers)
        object.__setattr__(self, "deferred", deferred)
        object.__setattr__(self, "expression", expression)

    @classmethod
    def bounded(
        cls,
        storage: str | TimeOperand | CycleTable,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> "RuntimeEnd":
        """Seed a register source from cycle bounds; None means unknown.

        Equal endpoints give a constant. A nonconstant table requires its
        point expression, not just bounds, and raises ValueError here.
        """
        if minimum is not None and minimum == maximum:
            return cls(storage, expression=TimeVariable(minimum))
        if isinstance(storage, CycleTable):
            raise ValueError("a cycle table end requires its proof expression")
        name = storage if isinstance(storage, str) else storage.register
        return cls(
            storage,
            expression=TimeVariable(terms=((cycle_axis(name, minimum, maximum), 1),)),
        )

    def _placed(self) -> TimeOperand:
        if isinstance(self.storage, CycleTable):
            raise RuntimeError("this time has no register; RuntimeMath.place gives one")
        return self.storage

    @property
    def register(self) -> str:
        """Return the underlying runtime register; RuntimeError before placement."""
        return self._placed().register

    @property
    def offset(self) -> int:
        """Return the literal cycles added to register; RuntimeError before placement."""
        return self._placed().offset

    @property
    def minimum(self) -> int | None:
        """Return the expression's lower cycle bound, or None for unknown time."""
        lower, _ = expression_limits(self.expression)
        return None if lower is None else math.ceil(lower)

    @property
    def maximum(self) -> int | None:
        """Return the expression's upper cycle bound, or None for unknown time."""
        _, upper = expression_limits(self.expression)
        return None if upper is None else math.floor(upper)


def held_registers(values: "Iterable[Time]") -> set[str]:
    """Return the registers these times read. Table and static times hold none."""
    return {
        value.register
        for value in values
        if isinstance(value, RuntimeEnd) and isinstance(value.storage, TimeOperand)
    }


def runtime_expression(value: RuntimeEnd) -> TimeExpression:
    """Return the immutable value identity, independent of mutable register storage."""
    return value.expression


@dataclass(frozen=True)
class MicrosecondBounds:
    """Inclusive native timestamp bounds in microseconds, possibly signed.

    minimum and maximum bound every legal point after cycle projection. They
    are conservative for unknown inputs and exact otherwise. The projection
    owner uses this pair to keep us separate from integer-cycle bounds.
    Construction stores endpoints unchanged; callers supply ordered values.
    """

    minimum: float
    maximum: float


def projected_bounds(prog, value: "Time") -> MicrosecondBounds:
    """Project correlated bounds to us at a native timestamp boundary.

    Unknown inputs remain conservative. Expression substitution failures
    propagate as RuntimeError; static values use their native parameter bounds.
    """
    if isinstance(value, RuntimeEnd):
        expression = runtime_expression(value)
        limits = projected_expression_bounds(expression)
        return MicrosecondBounds(
            limits.minimum / get_fclk(prog), limits.maximum / get_fclk(prog)
        )
    lower, upper = bounds(value)
    return MicrosecondBounds(lower, upper)


def parameter_expression(
    prog, value: float | QickParam, *, cycles: bool = False
) -> TimeExpression:
    """Describe an already-rounded native parameter without emitting instructions.

    Inputs normally use us; cycles=True describes raw register initialization.
    Shared loop names use the same compiler-owned variable identity.
    """
    factor = 1 if cycles else get_fclk(prog)
    if isinstance(value, TableParam):
        return lookup_expression(
            prog,
            f"table:{value.loop}",
            tuple(round(v * factor) for v in value.values),
            value.loop,
        )
    if not isinstance(value, QickParam):
        return TimeVariable(round(value * factor))
    axes = prog._timeline_book.cycle_axes
    terms: list[tuple[CycleAxis, int]] = []
    for name, span in value.spans.items():
        count = prog.loop_dict[name]
        if count > 1:
            if name not in axes:
                axes[name] = cycle_axis(
                    name, 0, count - 1, CycleProducer(((name, count),))
                )
            terms.append((axes[name], round(span * factor / (count - 1))))
    return TimeVariable(round(value.start * factor), tuple(terms))


def time_expression(prog, value: "Time") -> TimeExpression:
    """Describe a relative end in integer cycles without register allocation."""
    return (
        runtime_expression(value)
        if isinstance(value, RuntimeEnd)
        else parameter_expression(prog, value)
    )


def _affine_ticks(prog, ticks: QickParam) -> TimeVariable:
    line = TimeVariable(Fraction(str(ticks.start)))
    for name, span in ticks.spans.items():
        count = prog.loop_dict[name]
        if count > 1:
            contribution = scale_time(
                source_expression(prog, name), Fraction(str(span)) / (count - 1)
            )
            combined = add_time(line, contribution)
            if not isinstance(combined, TimeVariable):
                raise RuntimeError("native affine time lost its loop algebra")
            line = combined
    return line


def pulse_expression(prog, value: "Time") -> TimeExpression:
    """Capture an unrounded generator timestamp in cycles for overlap proofs.

    Native pulses can extend an earlier tail before any integer boundary.
    Preserve its fractional part and sweep identity without allocating storage.
    """
    if isinstance(value, RuntimeEnd):
        tail = value.native
        if tail is None:
            return runtime_expression(value)
        if tail.rounded is None:
            return pulse_expression(prog, tail.elapsed)
        return add_time(
            runtime_expression(value),
            pulse_expression(prog, add_unrounded_us(tail.elapsed, -tail.rounded)),
        )
    ticks = value * get_fclk(prog)
    if isinstance(ticks, TableParam):
        # These fractional points are proof components, not a register recipe.
        count = prog.loop_dict[ticks.loop]
        axis = cycle_axis(
            ticks.loop, 0, count - 1, CycleProducer(((ticks.loop, count),))
        )
        points = np.asarray([Fraction(str(t)) for t in ticks.values], dtype=object)
        return TimeVariable(components=((axis, points),))
    if isinstance(ticks, QickParam):
        return _affine_ticks(prog, ticks)
    return TimeVariable(Fraction(str(ticks)))


def native_event_expression(prog, value: "Time") -> TimeExpression:
    """Capture a physical event end with a safe integer-cycle projection.

    Raw us ends may include fractional waveform/ADC cycles. Ceil each legal
    point here, before integer reference debits; do not round a physical end
    like a register initialization. RuntimeEnd already stores integer cycles
    and retains its expression unchanged. This emits no instructions and does
    not participate in the module owner's separate event-plus-post rounding.
    Missing native sweep dimensions raise KeyError.
    """
    if isinstance(value, RuntimeEnd):
        return runtime_expression(value)
    ticks = value * get_fclk(prog)
    if not isinstance(ticks, QickParam):
        return TimeVariable(ceil_tick(ticks))
    if isinstance(ticks, TableParam):
        return lookup_expression(
            prog,
            f"event:{ticks.loop}",
            tuple(ceil_tick(v) for v in ticks.values),
            ticks.loop,
        )
    axes = {name: prog.loop_dict[name] for name in ticks.spans}
    if len(axes) > 1:
        return ceiled_time(_affine_ticks(prog, ticks))
    raw = np.asarray(ticks.to_array(axes, all_loops=True), dtype=float)
    points = np.asarray(
        [ceil_tick(float(point)) for point in raw.flat], dtype=np.int64
    ).reshape(raw.shape)
    return point_time(", ".join(axes), axes, points)


def source_expression(prog, name: str) -> TimeExpression:
    """Return a register's current point provenance, or its certified unknown range."""
    book = prog._timeline_book
    if name in book.source_expressions:
        return book.source_expressions[name]
    if name in prog.loop_dict:
        count = prog.loop_dict[name]
        if name not in book.cycle_axes:
            book.cycle_axes[name] = cycle_axis(
                name, 0, count - 1, CycleProducer(((name, count),))
            )
        return TimeVariable(terms=((book.cycle_axes[name], 1),))
    register = prog.reg_dict.get(name)
    if register is not None and register.init is not None:
        raw = register.init
        if isinstance(raw, TableRawParam):
            return lookup_expression(prog, name, raw.values, raw.loop)
        return parameter_expression(prog, QickParam(raw.start, raw.spans), cycles=True)
    limits = prog._time_bounds.describe(prog, name)
    if limits.minimum == limits.maximum:
        return TimeVariable(limits.minimum)
    return TimeVariable(terms=((cycle_axis(name, limits.minimum, limits.maximum), 1),))


def bounded_source_expression(
    prog, name: str, minimum: int, maximum: int
) -> TimeExpression:
    """Describe a Repeat count using known points or its author-guaranteed range."""
    register = prog.reg_dict.get(name)
    if (
        name in prog._timeline_book.source_expressions
        or name in prog.loop_dict
        or (register is not None and register.init is not None)
    ):
        expression = source_expression(prog, name)
        if not unbounded_time(expression):
            return expression
    return (
        TimeVariable(minimum)
        if minimum == maximum
        else TimeVariable(
            terms=(
                (
                    cycle_axis(
                        name,
                        minimum,
                        maximum,
                        CycleProducer(
                            reconstruction=prog._timeline_book.source_expressions.get(
                                name
                            )
                        ),
                    ),
                    1,
                ),
            )
        )
    )


def lookup_expression(
    prog, name: str, values: tuple[int, ...], selector: str
) -> TimeExpression:
    """Preserve one lookup's legal points using the selector at this occurrence."""
    index = source_expression(prog, selector)
    reconstruction = None
    if len(values) > 1:
        step = values[1] - values[0]
        if all(value == values[0] + step * i for i, value in enumerate(values)):
            reconstruction = add_time(TimeVariable(values[0]), scale_time(index, step))
    axes = expression_axes(index)
    if len(axes) > 1:
        if reconstruction is not None:
            return reconstruction
        return TimeVariable(
            terms=(
                (
                    cycle_axis(
                        name,
                        min(values),
                        max(values),
                        CycleProducer(selection=(index, values)),
                    ),
                    1,
                ),
            )
        )
    points = evaluate_time(index, axes)
    if points is None:
        return TimeVariable(terms=((cycle_axis(name, min(values), max(values)), 1),))
    selected = np.asarray(values, dtype=np.int64)[points.astype(np.int64)]
    lower, upper = int(selected.min()), int(selected.max())
    if lower == upper:
        return TimeVariable(lower)
    variable = cycle_axis(
        name,
        lower,
        upper,
        CycleProducer(
            tuple(axes.items()),
            tuple(int(v) for v in selected.flat),
            reconstruction=reconstruction,
            selection=(index, values),
        ),
    )
    return TimeVariable(terms=((variable, 1),))


Time = float | QickParam | RuntimeEnd
LIMIT = 2**31 - 1


@dataclass(frozen=True)
class EventEnd:
    """Unrounded output end as an origin plus a fractional offset in us.

    origin is the timeline placement point, possibly an integer-cycle register.
    offset includes resolved event start offset and waveform/ADC duration;
    a runtime offset is already an integer-cycle value.
    Keeping it separate defers ceil until the owner adds its post-delay.
    native retains the integer length lattice for runtime conversion, or None
    for operations without a swept generator length.
    rounded contains ceiled event boundaries used only for same-channel
    no-overlap proof after a nonnegative post; it never supplies aggregate time.
    """

    origin: Time
    offset: Time
    # The ceiled event boundary, retained only for same-channel no-overlap proof.
    rounded: tuple["Time", ...] = ()
    # Exact static offset in tProc cycles, retained only inside this operation.
    static_cycles: Fraction | None = None
    native: NativeLength | None = None


@dataclass(frozen=True)
class SelectedEventEnd:
    """Raw selected output offsets and paired posts, relative to origin (us).

    selector is a certified zero-based register. offsets and posts have equal
    nonzero lengths in selector order. rounded carries physical channel ends
    solely for coverage proof; it is never the aggregate timing source.
    native pairs each offset with its generator-length lattice when available.
    """

    origin: Time
    selector: str
    offsets: tuple[float | QickParam, ...]
    posts: tuple[float | QickParam, ...]
    rounded: tuple[Time, ...] = ()
    native: tuple[NativeLength, ...] = ()


def _needs_cycles(a: float | QickParam, b: float | QickParam) -> bool:
    """Return whether a table meets another sweep, which us arithmetic rejects."""
    swept = all(isinstance(v, QickParam) and v.is_sweep() for v in (a, b))
    return swept and (isinstance(a, TableParam) or isinstance(b, TableParam))


def optional_time_bounds(prog, value: Time) -> tuple[float, float] | None:
    """Return finite us bounds, or None for an unbounded runtime value."""
    if isinstance(value, RuntimeEnd):
        if value.minimum is None or value.maximum is None:
            return None
        return value.minimum / get_fclk(prog), value.maximum / get_fclk(prog)
    return bounds(value)


def time_bounds(prog, value: Time) -> tuple[float, float]:
    """Require finite us bounds; runtime-only inputs raise ValueError."""
    result = optional_time_bounds(prog, value)
    if result is None:
        raise ValueError("runtime-only time has no compile-time bounds")
    return result


def _csd(value: int) -> list[tuple[int, int]]:
    digits: list[tuple[int, int]] = []
    exponent = 0
    while value:
        if value & 1:
            sign = 2 - value % 4
            digits.append((exponent, sign))
            value -= sign
        value //= 2
        exponent += 1
    return digits


def _conversion_weight(ratio: Fraction, clock: float, tproc: float) -> int:
    # For each residue modulo 256 the ceil error grows with n. Its final
    # member therefore bounds every length <=500us, without a point table.
    maximum = math.floor(500 * clock)
    lower = math.ceil(256 * ratio)
    upper = math.floor(256 * (ratio + Fraction(str(tproc)) / maximum))
    candidates = []
    for weight in range(lower, upper + 1):
        if all(
            Fraction((n * weight + 255) // 256) - n * ratio <= Fraction(str(tproc))
            for n in range(max(0, maximum - 255), maximum + 1)
        ):
            candidates.append(weight)
    if not candidates:
        raise ValueError(
            "k=8 runtime conversion cannot meet the 500us/1us error budget"
        )
    return min(candidates, key=lambda weight: (len(_csd(weight)), weight))


class EventTime(Macro):
    """Write one runtime event time to the transient s14 output register.

    base names a captured runtime origin with its literal cycle displacement.
    offset is integer tProc cycles or a zero-displacement RuntimeEnd operand.
    expression proves the same base + offset event time in relative tProc
    cycles; it is compile-time provenance, not another runtime calculation.

    Translation compares expression with TimelineBook.output_time. A proven
    constant difference that fits an ALU immediate updates s14 by that amount,
    or emits nothing for zero; otherwise it loads base + offset. Every RuntimeEnd
    operand needs a register before translation, when QICK writes the initial
    values. It then caches expression as output_time.
    Native/raw s14 writes and branch flow invalidate that cache. Timeline event
    self-copies leave it valid. s14 does not own persistent timeline storage:
    consumers must capture ends before a later operation can overwrite it.
    """

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self, base: RuntimeEnd, offset: RuntimeEnd | int, expression: TimeExpression
    ):
        self.base = base
        self.offset = offset
        self.expression = expression

    def translate(self, prog) -> None:
        book = prog._timeline_book
        previous = book.output_time
        delta = (
            None if previous is None else difference_limits(self.expression, previous)
        )
        if (
            delta is not None
            and delta[0] == delta[1]
            and delta[0] is not None
            and fits_literal(int(delta[0]))
        ):
            amount = int(delta[0])
            if amount:
                WriteRegOp(
                    dst="s_out_time", lhs="s_out_time", op="+", rhs=amount
                ).translate(prog)
        elif isinstance(self.offset, RuntimeEnd):
            base = self.base.register
            if self.base.offset:
                WriteRegOp(
                    dst="s_out_time", lhs=base, op="+", rhs=self.base.offset
                ).translate(prog)
                base = "s_out_time"
            WriteRegOp(
                dst="s_out_time", lhs=base, op="+", rhs=self.offset.register
            ).translate(prog)
        else:
            amount = self.base.offset + self.offset
            if amount:
                WriteRegOp(
                    dst="s_out_time", lhs=self.base.register, op="+", rhs=amount
                ).translate(prog)
            else:
                WriteReg(dst="s_out_time", src=self.base.register).translate(prog)
        book.output_time = self.expression


class RuntimeMath(Macro):
    """Prepare integer cycle arithmetic and conditional candidate selection."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, prog):
        super().__init__()
        # The program owns this plan through its timeline macros.
        self._owner = ref(prog)
        self.operations: list[Macro] = []
        self.floors: dict[tuple[int, int], tuple[Time, Time, Time]] = {}
        self.scratch_registers: dict[int, str] = {}
        # Incoming operands remain readable through this plan's native source
        # translation, even if preprocessing removes them from the live book.
        # Nested plans inherit only reserved temporaries, not the enclosing
        # emission's stale entry ends. Their own entry operands are live now.
        self.claimed = set(prog._timeline_live_registers())
        previous = prog._timeline_book.math if prog._timeline_book.preparing else None
        self.reserved = set() if previous is None else previous.reserved.copy()
        self.claimed.update(self.reserved)

    @property
    def prog(self):
        """Borrow the program while its timeline is being compiled."""
        owner = self._owner()
        if owner is None:
            raise ReferenceError("timeline program was released")
        return owner

    def capture(self, value: Time) -> RuntimeEnd:
        """Resolve a time to an end, leaving a table with the compiler.

        A TableParam keeps QICK's nearest integer cycles at each point and takes
        no register. A small constant becomes a literal on the zero register.
        An end is returned unchanged; a linear sweep takes a register in cycles.
        """
        if isinstance(value, RuntimeEnd):
            return value
        if isinstance(value, TableParam):
            raw = self.prog.us2cycles(value)
            raw.to_steps(self.prog.loop_dict)
            self.check(raw.minval(), raw.maxval())
            return RuntimeEnd(
                CycleTable(value.loop, raw.values),
                expression=lookup_expression(
                    self.prog, f"table:{value.loop}", raw.values, value.loop
                ),
                table=value,
            )
        known = self._known_cycles(value)
        if isinstance(known, int) and fits_literal(known):
            return RuntimeEnd(TimeOperand("s0", known), expression=TimeVariable(known))
        return self.cycles(value)

    def place(self, value: RuntimeEnd) -> RuntimeEnd:
        """Return value with a register, giving its table one when it has none.

        Call while macros preprocess: QICK writes initial register values before
        it translates the first macro. A table that differs by a literal from one
        already placed reads that register plus the literal.
        """
        table = value.storage
        if isinstance(table, TimeOperand):
            return value
        operand = self.prog.table_operand(table)
        self.prog._time_bounds.sweep_times.add(operand.register)
        return replace(value, storage=operand)

    def _known_cycles(self, value: Time | TimeExpression) -> int | CycleTable | None:
        """Return cycles the compiler knows as one constant or one loop's table."""
        if isinstance(value, TableParam):
            value = self.capture(value)
        if isinstance(value, RuntimeEnd):
            if isinstance(value.storage, CycleTable):
                return value.storage
            return value.minimum if value.minimum == value.maximum else None
        if isinstance(value, QickParam):
            if value.is_sweep():
                return None
            value = value.start
        if isinstance(value, (float, int)):
            return round(value * get_fclk(self.prog))
        return None

    @staticmethod
    def _pointwise(
        values: Sequence[int | CycleTable | None],
        function: Callable[[Sequence[int]], int],
    ) -> CycleTable | None:
        """Combine constants and at least one table, all tables on one loop.

        function receives each point's cycles in the order of values.
        Return None when a value is unknown or the tables follow several loops:
        only the tProc knows the first, and the second would need a 2-D table.
        """
        tables = [value for value in values if isinstance(value, CycleTable)]
        if None in values or len({table.loop for table in tables}) != 1:
            return None
        rows = zip(
            *(
                value.words
                if isinstance(value, CycleTable)
                else (value,) * len(tables[0].words)
                for value in values
            ),
            strict=True,
        )
        return CycleTable(tables[0].loop, tuple(function(row) for row in rows))

    def event_time(self, base: RuntimeEnd, offset: float | QickParam) -> RuntimeEnd:
        """Place a runtime event in s14 without allocating event-time storage.

        The returned operand is transient. Capture any persistent timeline end
        before another event or native macro can overwrite the output register.
        Native sweep offsets retain their QICK time registers.
        """
        operand: RuntimeEnd | int = (
            self.capture(offset)
            if isinstance(offset, QickParam) and offset.is_sweep()
            else round(
                (offset.start if isinstance(offset, QickParam) else offset)
                * get_fclk(self.prog)
            )
        )
        result = self._operation_result(
            base,
            "+",
            operand,
            limits=self._sum_limits(base, operand),
            storage=TimeOperand("s_out_time"),
        )
        event = self._pointwise(
            (
                self._known_cycles(base),
                operand if isinstance(operand, int) else self._known_cycles(operand),
            ),
            sum,
        )
        if event is not None:
            base = RuntimeEnd(event, expression=result.expression)
            operand = 0
        self.operations.append(
            EventTime(
                self.place(base),
                operand if isinstance(operand, int) else self.cycles(operand),
                result.expression,
            )
        )
        return result

    def native_end(
        self, aggregate: float | QickParam, native: NativeLength
    ) -> RuntimeEnd:
        """Ceil one aggregate using a checked CSD upper fabric conversion.

        Only runtime cross-grid values reach here. Static and integer-affine
        conversions stay exact. Every multiply/shift intermediate is signed32.
        """
        clock = native.clock
        raw = native.value * clock
        counts = (
            QickParam(round(raw.start), {k: round(v) for k, v in raw.spans.items()})
            if isinstance(raw, QickParam)
            else round(raw)
        )
        ratio = Fraction(str(get_fclk(self.prog))) / Fraction(str(clock))
        weight = _conversion_weight(ratio, clock, get_fclk(self.prog))
        sources = self.prog._timeline_book.native_length_sources
        key = (
            (
                round(counts.start),
                tuple(sorted((k, round(v)) for k, v in counts.spans.items())),
            )
            if isinstance(counts, QickParam)
            else (counts, ())
        )
        if key not in sources:
            sources[key] = self.cycles(counts / get_fclk(self.prog))
        source = sources[key]
        product = self.multiply(source, weight)
        tail = (aggregate - native.value) * get_fclk(self.prog)
        if isinstance(tail, QickParam):
            constant = tail.start
            spans = {
                k: amount
                for k, v in tail.spans.items()
                if (amount := round(v * 256)) != 0
            }
        else:
            constant, spans = tail, {}
        # The product is integer. Ceil the fractional bias once, keeping the
        # public 1e-10-cycle tolerance at the complete aggregate boundary.
        nearest = round(constant * 256)
        bias = (
            nearest
            if abs(constant - nearest / 256) <= 1e-10
            else math.ceil(constant * 256)
        )
        if spans:
            tail_value = self.cycles(QickParam(bias + 255, spans) / get_fclk(self.prog))
            numerator = self.op(
                product,
                "+",
                tail_value,
                limits=self._sum_limits(product, tail_value),
                target=product.register,
            )
        else:
            numerator = self.op(
                product,
                "+",
                bias + 255,
                limits=self._sum_limits(product, bias + 255),
                target=product.register,
            )
        if numerator.minimum is None or numerator.maximum is None:
            raise RuntimeError("native conversion lost its known bounds")
        result = self.op(
            numerator,
            "ASR",
            8,
            limits=(numerator.minimum // 256, numerator.maximum // 256),
            target=product.register,
        )
        return RuntimeEnd(
            result.register,
            expression=shifted_time(runtime_expression(numerator), 8),
        )

    def multiply(self, value: RuntimeEnd, factor: int) -> RuntimeEnd:
        """Multiply by a nonnegative integer with checked CSD shifts/adds.

        Factor 1 returns value itself, which may still be a table or a literal.
        """
        if factor < 0:
            raise ValueError("constant multiplication requires a nonnegative factor")
        if factor == 1:
            return value
        value = self.cycles(value)
        digits = _csd(factor)
        if not digits:
            return self.cycles(0.0)
        coefficient = 1
        result = self.snapshot(value)
        previous = digits[-1][0]
        for exponent, sign in reversed(digits[:-1]):
            shift = previous - exponent
            while shift:
                amount = min(15, shift)
                result = self.op(
                    result,
                    "SL",
                    amount,
                    limits=(
                        None if result.minimum is None else result.minimum << amount,
                        None if result.maximum is None else result.maximum << amount,
                    ),
                    target=result.register,
                )
                coefficient <<= amount
                shift -= amount
            coefficient += sign
            result = self.op(
                result,
                "+" if sign > 0 else "-",
                value,
                # Both operands are multiples of this same native source.
                limits=(
                    None if value.minimum is None else coefficient * value.minimum,
                    None if value.maximum is None else coefficient * value.maximum,
                ),
                target=result.register,
            )
            previous = exponent
        while previous:
            amount = min(15, previous)
            result = self.op(
                result,
                "SL",
                amount,
                limits=(
                    None if result.minimum is None else result.minimum << amount,
                    None if result.maximum is None else result.maximum << amount,
                ),
                target=result.register,
            )
            previous -= amount
        return result

    def reconstruct(
        self,
        expression: TimeExpression,
        inputs: dict[CycleAxis, RuntimeEnd],
        captured_ends: Sequence[RuntimeEnd] = (),
    ) -> RuntimeEnd:
        """Materialize exact cycle algebra using captured branch-entry inputs.

        Integer producer algebra uses native axis registers and captured entry
        snapshots, never an automatically allocated point table or stale storage.
        captured_ends are immutable incoming timeline values. Reuse their cycle
        algebra before reading source variables, which may have been overwritten
        since those ends were computed. Other variables must be known on the
        point grid or supplied in inputs.
        """
        for captured in captured_ends:
            delta = add_time(expression, scale_time(runtime_expression(captured), -1))
            if isinstance(delta, TimeVariable):
                lower, upper = expression_limits(delta)
                if lower is not None and lower >= 0:
                    if upper == 0:
                        return captured
                    return self.add(captured, self.reconstruct(delta, inputs))
        if isinstance(expression, TimeAbs):
            operation = expression.runtime
            if operation.kind in ("max", "min"):
                return self.cycles(
                    self.join(
                        operation.operands,
                        inputs,
                        captured_ends,
                        maximum=operation.kind == "max",
                    )
                )
            values = [
                self.reconstruct(item, inputs, captured_ends)
                for item in operation.operands
            ]
            if operation.kind == "add":
                return self.add(values[0], values[1])
            if operation.kind == "scale":
                coefficient = operation.coefficient
                if coefficient != int(coefficient):
                    raise RuntimeError("runtime recipe requires an integer multiplier")
                scaled = self.multiply(values[0], abs(int(coefficient)))
                return scaled if coefficient >= 0 else self.subtract(0.0, scaled)
            raise RuntimeError(f"unknown runtime recipe: {operation.kind}")
        return self._reconstruct_linear(expression, inputs)

    def _reconstruct_linear(
        self, expression: TimeVariable, inputs: dict[CycleAxis, RuntimeEnd]
    ) -> RuntimeEnd:
        quotient = self._reconstruct_quotients(expression, inputs)
        if quotient is not None:
            return quotient
        if all(
            variable not in inputs
            and len(variable.producer.axes) == 1
            and variable.producer.points is None
            for variable, _ in expression.terms
        ):
            spans: dict[str, int] = {}
            for variable, coefficient in expression.terms:
                axis, count = variable.producer.axes[0]
                amount = coefficient * (count - 1)
                if amount != int(amount):
                    raise RuntimeError(
                        "fractional cycle span lost its conversion recipe"
                    )
                spans[axis] = spans.get(axis, 0) + int(amount)
            return self.cycles(
                QickParam(float(expression.constant), spans) / get_fclk(self.prog)
            )
        result = self.cycles(float(expression.constant) / get_fclk(self.prog))
        # Only storage written by this sum may be reused. A first term returned
        # unchanged can be an entry input that a later reader still needs.
        own = None if result.register == "s0" else result.register
        for variable, coefficient in expression.terms:
            if coefficient != int(coefficient):
                raise RuntimeError(
                    "fractional cycle coefficient lost its conversion recipe"
                )
            coefficient = int(coefficient)
            term = self._linear_term(variable, inputs)
            scaled = self.multiply(term, abs(coefficient))
            read = held_registers([result, scaled])
            result = (
                self.add(result, scaled, target=own)
                if coefficient > 0
                else self.subtract(result, scaled)
            )
            written = held_registers([result]) - read
            own = written.pop() if written else own
        return result

    def _linear_term(
        self, variable: CycleAxis, inputs: dict[CycleAxis, RuntimeEnd]
    ) -> RuntimeEnd:
        """Read or rebuild one variable of a linear expression.

        An input is returned as it stands, so its register is not the caller's.
        """
        if variable in inputs:
            return inputs[variable]
        if variable.producer.reconstruction is not None:
            term = self.reconstruct(variable.producer.reconstruction, inputs)
            return replace(term, expression=TimeVariable(terms=((variable, 1),)))
        if variable.producer.fixed_point is not None:
            return self._reconstruct_fixed_point(variable, inputs)
        if variable.producer.selection is not None:
            index, words = variable.producer.selection
            selected = self.cycles(self.reconstruct(index, inputs))
            return self.selected_end(
                selected.register,
                tuple(word / get_fclk(self.prog) for word in words),
                selector_expression=index,
            )
        if len(variable.producer.axes) == 1 and variable.producer.points is None:
            axis, count = variable.producer.axes[0]
            return self.cycles(QickParam(0, {axis: count - 1}) / get_fclk(self.prog))
        raise RuntimeError(
            f"{variable.name}: integer time expression lost its runtime producer"
        )

    def _reconstruct_quotients(
        self, expression: TimeVariable, inputs: dict[CycleAxis, RuntimeEnd]
    ) -> RuntimeEnd | None:
        """Recover whole integer shifts before reconstructing rational proof terms."""
        for variable, coefficient in expression.terms:
            recipe = variable.producer
            if recipe.rounding_remainder and recipe.fixed_point is not None:
                numerator, shift = recipe.fixed_point
                divisor = 1 << shift
                copies = -coefficient * divisor
                if copies != int(copies):
                    raise RuntimeError(
                        "fractional conversion lost its complete quotient"
                    )
                quotient = add_time(
                    scale_time(numerator, Fraction(1, divisor)),
                    TimeVariable(terms=((variable, Fraction(-1, divisor)),)),
                )
                rest = add_time(expression, scale_time(quotient, -copies))
                converted = self._reconstruct_fixed_point(variable, inputs)
                scaled = self.multiply(converted, abs(int(copies)))
                remainder = self.reconstruct(rest, inputs)
                return (
                    self.add(remainder, scaled)
                    if copies > 0
                    else self.subtract(remainder, scaled)
                )
        return None

    def _reconstruct_fixed_point(
        self, variable: CycleAxis, inputs: dict[CycleAxis, RuntimeEnd]
    ) -> RuntimeEnd:
        if variable.producer.fixed_point is None:
            raise RuntimeError("fixed-point producer has no numerator")
        numerator, shift = variable.producer.fixed_point
        raw = self.reconstruct(numerator, inputs)
        if raw.minimum is None or raw.maximum is None:
            raise RuntimeError("fixed-point reconstruction lost bounds")
        result = self.op(
            raw, "ASR", shift, limits=(raw.minimum >> shift, raw.maximum >> shift)
        )
        expression = TimeVariable(terms=((variable, 1),))
        if variable.producer.rounding_remainder:
            divisor = 1 << shift
            expression = add_time(
                scale_time(numerator, Fraction(1, divisor)),
                TimeVariable(terms=((variable, Fraction(-1, divisor)),)),
            )
        return RuntimeEnd(result.register, expression=expression)

    def join(
        self,
        values: Sequence[Time | TimeExpression],
        inputs: dict[CycleAxis, RuntimeEnd] | None = None,
        captured_ends: Sequence[RuntimeEnd] = (),
        *,
        maximum: bool = True,
        target: str | None = None,
    ) -> Time:
        """Materialize one N-way max/min from original recipes and live bindings.

        values are reference-relative microseconds, captured cycle registers,
        or integer cycle expressions with original producer recipes.
        With inputs supplied, reconstruct branch results from entry registers;
        otherwise RuntimeEnd values are opaque live operands. Captured entry
        max values never expand into historical source-register reads.
        Constants and tables of one loop combine at compile time, point by point.
        target may alias the first operand only when that operand is dead.
        """
        if not values:
            raise ValueError("time choice requires at least one value")
        expressions = tuple(
            value
            if isinstance(value, (TimeVariable, TimeAbs))
            else time_expression(self.prog, value)
            for value in values
        )
        captured = self._readable_ends(values, inputs, captured_ends)
        bindings = {runtime_expression(value): value for value in captured}
        plan = plan_time_choice(expressions, maximum=maximum, captured=tuple(bindings))
        # A max is no earlier than any operand, so each operand's debt remains
        # sufficient after the join. A min cannot inherit that guarantee.
        deferred = self._choice_debts(values) if maximum else ()
        covers = self._choice_coverage(values) if maximum else ()
        if len(plan.residuals) == 1:
            selected = substitute_time(
                add_time(plan.common, plan.residuals[0]), plan.atoms
            )
            for value, expression in zip(values, expressions, strict=True):
                if (
                    not isinstance(value, (TimeVariable, TimeAbs))
                    and (inputs is None or not isinstance(value, RuntimeEnd))
                    and difference_limits(selected, expression) == (0, 0)
                ):
                    if isinstance(value, RuntimeEnd):
                        return (
                            replace(value, covers=covers, deferred=deferred)
                            if maximum
                            else value
                        )
                    if not deferred:
                        return value
        sources = {} if inputs is None else inputs.copy()
        for axis, expression in plan.atoms.items():
            if expression in bindings:
                sources[axis] = bindings[expression]
        table = self._pointwise(
            [self._known_cycles(value) for value in values],
            max if maximum else min,
        )
        if table is not None:
            return RuntimeEnd(
                table,
                covers=covers,
                deferred=deferred,
                expression=choose_time(*expressions, maximum=maximum),
                table=self.table_choice(values, maximum=maximum),
            )
        merged = self._join_each_loop(values, maximum=maximum)
        if merged is not None:
            return self.join(
                merged, inputs, captured_ends, maximum=maximum, target=target
            )
        result = self._choose_at_runtime(plan, sources, maximum=maximum, target=target)
        proof = choose_time(*expressions, maximum=maximum)
        return replace(
            result,
            expression=proof,
            covers=covers,
            deferred=deferred,
            table=self.table_choice(values, maximum=maximum),
        )

    def _choose_at_runtime(
        self,
        plan: TimeChoicePlan,
        sources: dict[CycleAxis, RuntimeEnd],
        *,
        maximum: bool,
        target: str | None,
    ) -> RuntimeEnd:
        """Rebuild the plan's operands and emit the comparisons between them."""
        shared = self.reconstruct(plan.common, sources)
        operands = [
            self.reconstruct(value, sources, (shared,)) for value in plan.residuals
        ]
        result = operands[0]
        destination = target
        if len(operands) > 1:
            destination = self.allocate() if target is None else target
        for operand in operands[1:]:
            result = self._select(result, operand, maximum=maximum, target=destination)
        return self.add(shared, result, target=destination)

    @staticmethod
    def _readable_ends(
        values: Sequence[Time | TimeExpression],
        inputs: dict[CycleAxis, RuntimeEnd] | None,
        captured_ends: Sequence[RuntimeEnd],
    ) -> tuple[RuntimeEnd, ...]:
        """Return the ends whose storage still holds them where the join runs."""
        ends = tuple(value for value in values if isinstance(value, RuntimeEnd))
        if inputs is None:
            return ends
        # The paths may have rewritten registers since, but never a table.
        tables = (end for end in ends if isinstance(end.storage, CycleTable))
        return (*captured_ends, *inputs.values(), *tables)

    def _join_each_loop(
        self, values: Sequence[Time | TimeExpression], *, maximum: bool
    ) -> list[Time | TimeExpression] | None:
        """Combine the tables of each loop, or return None if every loop has one.

        Loops advance at different times, so the tProc compares what remains.
        """
        rest: list[Time | TimeExpression] = []
        loops: dict[str, list[Time]] = {}
        for value in values:
            known = self._known_cycles(value)
            if isinstance(known, CycleTable) and not isinstance(
                value, (TimeVariable, TimeAbs)
            ):
                loops.setdefault(known.loop, []).append(value)
            else:
                rest.append(value)
        if all(len(tables) == 1 for tables in loops.values()):
            return None
        return [
            *rest,
            *(self.join(tables, maximum=maximum) for tables in loops.values()),
        ]

    @staticmethod
    def _choice_coverage(values: Sequence[Time | TimeExpression]) -> tuple[Time, ...]:
        """A maximum covers every input boundary, even when equal inputs collapse."""
        return tuple(
            item
            for value in values
            if not isinstance(value, (TimeVariable, TimeAbs))
            for item in (
                value,
                *(value.covers if isinstance(value, RuntimeEnd) else ()),
            )
        )

    @staticmethod
    def _choice_debts(
        values: Sequence[Time | TimeExpression],
    ) -> tuple[DeferredCoverage, ...]:
        """Collect the physical boundaries each operand still owes time to cover."""
        return tuple(
            proof
            for value in values
            if isinstance(value, RuntimeEnd)
            for proof in value.deferred
        )

    def source(
        self,
        name: str,
        range_hint: tuple[int, int] | None = None,
        *,
        author: bool = False,
    ) -> RuntimeEnd:
        """Read cycle bounds, permitting unbounded author inputs when requested.

        Hints are author guarantees, not hardware checks. Certified framework
        sources keep their existing producer audit.
        """
        register = self.prog.reg_dict.get(name)
        table_init = register is not None and isinstance(register.init, TableRawParam)
        if not author:
            limits = self.prog._time_bounds.source(self.prog, name)
        else:
            try:
                self.prog._get_reg(name)
            except KeyError as exc:
                raise ValueError(f"{name}: unknown time register") from exc
            if range_hint is not None:
                if (
                    name in self.prog._time_bounds.framework_sources
                    or not self.prog._time_bounds.author_source(name)
                    or name in self.prog.loop_dict
                    or table_init
                ):
                    # A hint supplies bounds, not permission to bypass owner audits.
                    self.prog._time_bounds.source(self.prog, name)
                limits = CycleBounds(*range_hint)
            elif (
                name not in self.prog.loop_dict
                and not table_init
                and self.prog._time_bounds.author_source(name)
            ):
                limits = None
            else:
                limits = self.prog._time_bounds.source(self.prog, name)
        if limits is None:
            expression = self.prog._timeline_book.source_expressions.get(name)
            if expression is None:
                expression = RuntimeEnd.bounded(name).expression
            return RuntimeEnd(name, expression=author_time_source(name, expression))
        expression = (
            bounded_source_expression(self.prog, name, limits.minimum, limits.maximum)
            if range_hint is not None
            else source_expression(self.prog, name)
        )
        return RuntimeEnd(name, expression=expression)

    def coverage_debt(
        self,
        raw: tuple[float | QickParam, ...],
        completed: tuple[float | QickParam, ...],
    ) -> int:
        """Prove a conservative tick debt from paired raw and aggregate ends.

        Both tuples use the same captured selection and origin. Subtract before
        taking bounds so shared sweep components cancel. The inequality
        ceil(a) - ceil(b) <= ceil(a - b) bounds the debt without a product grid
        or instructions. Native fractional metadata remains the timing source.
        """
        debt = 0
        for physical, aggregate in zip(raw, completed, strict=True):
            difference = native_event_expression(self.prog, physical - aggregate)
            upper = expression_limits(difference)[1]
            if upper is None:
                raise RuntimeError("selected coverage debt lost its finite range")
            debt = max(debt, math.ceil(upper))
        return debt

    def _selection_operand(self, value: Time) -> int | str:
        """Resolve a ceiled candidate to literal cycles or its live register."""
        if isinstance(value, RuntimeEnd):
            return self.cycles(value).register
        if isinstance(value, QickParam) and value.is_sweep():
            return self.cycles(value).register
        scalar = value.start if isinstance(value, QickParam) else value
        if isinstance(scalar, RuntimeEnd):
            return scalar.register
        return round(scalar * get_fclk(self.prog))

    def selected_end(
        self,
        selector: str,
        values: tuple[float | QickParam, ...],
        *,
        selector_expression: TimeExpression | None = None,
        native: tuple[NativeLength, ...] = (),
    ) -> RuntimeEnd:
        """Select statically ceiled candidate offsets without allocating time data.

        Static candidates ceil exactly. Swept generator candidates use native's
        paired integer lattice for runtime fixed-point conversion. Native loop
        axes retain their register initialization. The already certified selector
        chooses the candidate at runtime, without longest-candidate padding.
        """
        candidates = tuple(
            align_end(self.prog, value, native[index] if native else None)
            for index, value in enumerate(values)
        )
        limits = [time_bounds(self.prog, value) for value in candidates]
        lower = min(round(lo * get_fclk(self.prog)) for lo, _ in limits)
        upper = max(round(hi * get_fclk(self.prog)) for _, hi in limits)
        self.check(lower, upper)
        operands = [self._selection_operand(value) for value in candidates]
        # The conditional writes below overwrite the first candidate's storage.
        first = candidates[0]
        register = (
            self.prog.writable_time_target(first.register)
            if isinstance(first, RuntimeEnd) and isinstance(first.storage, TimeOperand)
            else None
        ) or self.allocate()
        for index, operand in enumerate(operands):
            inst = {
                "CMD": "REG_WR",
                "DST": self.prog._get_reg(register),
                "SRC": "imm" if isinstance(operand, int) else "op",
            }
            inst["LIT" if isinstance(operand, int) else "OP"] = (
                f"#{operand}"
                if isinstance(operand, int)
                else self.prog._get_reg(operand)
            )
            if index:
                self.operations.append(
                    AsmInst(
                        inst={
                            "CMD": "TEST",
                            "OP": f"{self.prog._get_reg(selector)} - #{index}",
                            "UF": "1",
                        },
                        addr_inc=1,
                    )
                )
                inst["IF"] = "Z"
            self.operations.append(AsmInst(inst=inst, addr_inc=1))
        # Candidate conversions have been consumed by the selection writes.
        # Their immutable expressions survive; their storage is no longer live.
        self._release(held_registers(candidates) - {register})
        return RuntimeEnd(
            register,
            expression=select_time(
                source_expression(self.prog, selector)
                if selector_expression is None
                else selector_expression,
                tuple(time_expression(self.prog, value) for value in candidates),
            ),
        )

    def _table_values(
        self, values: Sequence[Time | TimeExpression]
    ) -> tuple[TableParam, list[float | TableParam]] | None:
        """Resolve only source-backed tables and static operands on one loop."""
        known: list[float | TableParam] = []
        for value in values:
            if isinstance(value, TableParam):
                known.append(value)
            elif isinstance(value, RuntimeEnd) and value.table is not None:
                known.append(self.prog.us2cycles(value.table) / get_fclk(self.prog))
            elif isinstance(value, RuntimeEnd):
                if value.minimum is None or value.minimum != value.maximum:
                    return None
                known.append(value.minimum / get_fclk(self.prog))
            elif isinstance(value, QickParam):
                if value.is_sweep():
                    return None
                known.append(value.start)
            elif isinstance(value, (float, int)):
                known.append(value)
            else:
                return None
        tables = [value for value in known if isinstance(value, TableParam)]
        if not tables or any(table.loop != tables[0].loop for table in tables):
            return None
        return tables[0], known

    def table_sum(
        self, left: Time, right: Time, *, subtract: bool = False
    ) -> TableParam | None:
        """Return per-point us for left + right, or left - right if subtract.

        Exactly one operand must be a TableParam or source-backed RuntimeEnd.
        The other must be static: numeric us, an unswept QickParam in us, or
        a RuntimeEnd with equal finite cycle bounds. RuntimeEnd table sources
        are read as their already-nearest tProc cycles, converted back to us.
        Return None for zero/two table sources, a swept QickParam or an
        unrelated nonconstant runtime end. Emit no instructions or new source.
        """
        resolved = self._table_values((left, right))
        if resolved is None:
            return None
        table, values = resolved
        if sum(isinstance(value, TableParam) for value in values) != 1:
            return None
        a, b = values
        return TableParam(
            table.loop,
            [
                (a.values[i] if isinstance(a, TableParam) else a)
                + (-1 if subtract else 1)
                * (b.values[i] if isinstance(b, TableParam) else b)
                for i in range(len(table.values))
            ],
        )

    def table_choice(
        self,
        values: Sequence[Time | TimeExpression],
        *,
        maximum: bool = True,
        selector: str | None = None,
    ) -> TableParam | None:
        """Return per-point us for an existing table/static time choice.

        Numeric/unswept QickParam operands are us. RuntimeEnd table sources
        are read as already-nearest tProc cycles and converted to us; fixed
        finite cycle bounds also count as static. Require at least one table
        and all tables on one loop. Return None for other runtime sources,
        swept QickParam, bare expressions, no tables or mixed table loops.

        Without selector, maximum chooses pointwise max when True, min when
        False. With selector, ignore maximum and choose candidate i at point
        i. Return None unless selector names the table loop and the number of
        candidates equals that loop's point count. This only records the
        existing choice; it emits no instructions or runtime source inference.
        """
        resolved = self._table_values(values)
        if resolved is None:
            return None
        table, known = resolved
        if selector is not None and (
            selector != table.loop or len(known) != len(table.values)
        ):
            return None
        points = [
            [
                value.values[i] if isinstance(value, TableParam) else value
                for value in known
            ]
            for i in range(len(table.values))
        ]
        choose = max if maximum else min
        return TableParam(
            table.loop,
            [
                row[i] if selector is not None else choose(row)
                for i, row in enumerate(points)
            ],
        )

    def cycles(self, value: Time) -> RuntimeEnd:
        """Resolve a time to a register operand, materializing literal offsets only here."""
        if isinstance(value, TableParam):
            value = self.capture(value)
        if isinstance(value, RuntimeEnd):
            value = self.place(value)
            return self.snapshot(value) if value.offset else value
        if isinstance(value, QickParam) and not any(value.spans.values()):
            value = value.start
        rounded, operand = self.prog.convert_scalar_or_linear_time(value)
        lo, hi = bounds(rounded)
        lower, upper = round(lo * get_fclk(self.prog)), round(hi * get_fclk(self.prog))
        self.check(lower, upper)
        if isinstance(operand, str):
            self.prog._time_bounds.sweep_times.add(operand)
            expression = parameter_expression(self.prog, rounded)
            return RuntimeEnd(operand, expression=expression)
        if operand == 0:
            return RuntimeEnd.bounded("s0", 0, 0)
        register = self.allocate()
        self.operations.append(WriteReg(dst=register, src=operand))
        return RuntimeEnd.bounded(register, lower, upper)

    @staticmethod
    def check(lower: int, upper: int) -> None:
        if lower < -(2**31) or upper > LIMIT:
            raise ValueError("timeline arithmetic may overflow signed 32-bit cycles")

    def check_end(self, end: Time) -> None:
        """Check an end without allocating registers for a static expression."""
        limits = optional_time_bounds(self.prog, end)
        if limits is None:
            return
        lo, hi = limits
        lower, upper = round(lo * get_fclk(self.prog)), round(hi * get_fclk(self.prog))
        self.check(lower, upper)
        if lower < 0:
            raise ValueError("timeline end must be nonnegative cycles")

    def time_parameter(self, value: RuntimeEnd | TableParam) -> QickParam:
        """Return a captured end or rounded table as a time parameter in us.

        Constant and affine results use QickParam. A known non-affine result
        on one loop uses TableParam. Runtime-only and other non-affine times
        raise RuntimeError. Reading a time never allocates hardware storage.
        """
        expression = (
            parameter_expression(self.prog, value)
            if isinstance(value, TableParam)
            else runtime_expression(value)
        )
        axes = expression_axes(expression)
        origin = known_time_point(expression, {})
        if origin is None:
            raise RuntimeError(
                "time is runtime-only; cannot evaluate it at compile time"
            )
        start = int(origin)
        spans = {}
        terms: list[tuple[CycleAxis, Fraction]] = []
        for axis, count in axes.items():
            if count > 1:
                endpoint = known_time_point(expression, {axis: count - 1})
                if endpoint is None:
                    raise RuntimeError(
                        "time is runtime-only; cannot evaluate it at compile time"
                    )
                span = int(endpoint) - start
                spans[axis] = span
                variable = cycle_axis(
                    axis, 0, count - 1, CycleProducer(((axis, count),))
                )
                terms.append((variable, Fraction(span, count - 1)))
        candidate = TimeVariable(start, tuple(terms))
        if difference_limits(expression, candidate) == (0, 0):
            return QickParam(start, spans) / get_fclk(self.prog)
        if len(axes) == 1:
            points = evaluate_time(expression, axes)
            if points is not None:
                (loop,) = axes
                return TableParam(loop, [int(point) for point in points]) / get_fclk(
                    self.prog
                )
        raise RuntimeError("non-affine time cannot be represented on one loop")

    def allocate(self) -> str:
        live = self.prog._timeline_live_registers()
        for register in self.prog._timeline_register_pool:
            if register not in self.claimed and register not in live:
                self.claimed.add(register)
                self.reserved.add(register)
                return register
        register = self.prog.add_reg(
            f"_timeline_end_{len(self.prog._timeline_register_pool)}"
        )
        self.prog._timeline_register_pool.append(register)
        self.claimed.add(register)
        self.reserved.add(register)
        return register

    def consume_inputs_in_plan(self) -> None:
        """Allow reuse after an input leaves the live book during this plan.

        Only for instructions that do not read incoming ends at translation.
        Call before planning any arithmetic. Enclosing reservations stay live.
        """
        self.claimed = self.reserved.copy()

    def _release(self, registers: set[str]) -> None:
        """Let later operations reuse temporaries whose last reader is emitted."""
        self.claimed -= registers
        self.reserved -= registers

    def scratch(self, index: int) -> str:
        # Mask intermediates and flat-top addresses are plan-local. Address
        # preparation is last; PulseByReg consumes them before the next plan.
        # Borrow only dead compiler ends, never QICK/author native scratch.
        if index not in self.scratch_registers:
            self.scratch_registers[index] = self.allocate()
        return self.scratch_registers[index]

    def _operation_operands(
        self, left: RuntimeEnd, operator: str, right: RuntimeEnd | int
    ) -> tuple[RuntimeEnd, RuntimeEnd | int]:
        """Place operands and fold literals for emission, not for time proofs."""
        left = self.place(left)
        if isinstance(right, RuntimeEnd):
            right = self.place(right)
            # s0 holds zero, so an end on it is a literal that needs no load.
            if operator == "+" and left.register == "s0":
                left, right = right, left
            # Fold C - (reg + k) to (C - k) - reg before allocating operands.
            if (
                operator == "-"
                and left.register == "s0"
                and right.offset
                and fits_literal(left.offset - right.offset)
            ):
                left = replace(
                    left, storage=TimeOperand("s0", left.offset - right.offset)
                )
                right = replace(right, storage=TimeOperand(right.register))
            if operator in ("+", "-") and right.register == "s0":
                literal = right.offset if operator == "+" else -right.offset
                if fits_literal(left.offset + literal):
                    right = right.offset
        return left, right

    def _operation_storage(
        self,
        left: RuntimeEnd,
        operator: str,
        right: RuntimeEnd | int,
        target: str | None,
    ) -> tuple[str, int]:
        """Lower operand storage, retaining stable register-plus-literal aliases."""
        left, right = self._operation_operands(left, operator, right)
        target = self.prog.writable_time_target(target)
        if isinstance(right, int) and operator in ("+", "-"):
            if operator == "+" and target is None and left.register != "s_out_time":
                return left.register, left.offset + right
            rhs: int | str = (
                right + left.offset if operator == "+" else right - left.offset
            )
        else:
            # Offset materializations belong to this operation, not its callers.
            # Their final reader is the WriteRegOp below. Original operands and
            # target aliases remain reserved for their existing consumers.
            temporaries: set[str] = set()
            if left.offset:
                left = self.cycles(left)
                temporaries.add(left.register)
            if isinstance(right, RuntimeEnd):
                if right.offset:
                    right = self.cycles(right)
                    temporaries.add(right.register)
                rhs = right.register
            else:
                rhs = right
            # REG_WR reads both inputs before replacing its destination.
            self._release(temporaries - {target})
        register = self.allocate() if target is None else target
        self.operations.append(
            WriteRegOp(dst=register, lhs=left.register, op=operator, rhs=rhs)
        )
        return register, 0

    def op(
        self,
        left: RuntimeEnd,
        operator: str,
        right: RuntimeEnd | int,
        *,
        limits: tuple[int | None, int | None],
        target: str | None = None,
    ) -> RuntimeEnd:
        register, offset = self._operation_storage(left, operator, right, target)
        return self._operation_result(
            left,
            operator,
            right,
            limits=limits,
            storage=TimeOperand(register, offset),
        )

    def _operation_result(
        self,
        left: RuntimeEnd,
        operator: str,
        right: RuntimeEnd | int,
        *,
        limits: tuple[int | None, int | None],
        storage: TimeOperand | CycleTable,
    ) -> RuntimeEnd:
        """Prove an arithmetic result without emitting or materializing operands."""
        covers: tuple[Time, ...] = ()
        deferred: list[DeferredCoverage] = []
        expression = None
        table = None
        if operator in ("+", "-"):
            table = self.table_sum(
                left,
                right if isinstance(right, RuntimeEnd) else right / get_fclk(self.prog),
                subtract=operator == "-",
            )
            rhs = (
                runtime_expression(right)
                if isinstance(right, RuntimeEnd)
                else TimeVariable(right)
            )
            expression = add_time(
                runtime_expression(left),
                rhs if operator == "+" else scale_time(rhs, -1),
            )
        if operator == "SL" and isinstance(right, int):
            expression = scale_time(runtime_expression(left), 1 << right)
        if operator == "ASR" and isinstance(right, int):
            numerator = runtime_expression(left)
            if expression_axes(numerator):
                expression = shifted_time(numerator, right)
        if operator == "+":
            right_minimum = right.minimum if isinstance(right, RuntimeEnd) else right
            if right_minimum is not None and right_minimum >= 0:
                covers = (left, *left.covers)
                for proof in left.deferred:
                    remaining = max(0, proof.cycles - right_minimum)
                    if remaining:
                        deferred.append(DeferredCoverage(proof.boundary, remaining))
                    else:
                        covers += (proof.boundary,)
        if expression is None:
            result = RuntimeEnd.bounded(storage, *limits)
        else:
            result = RuntimeEnd(
                storage,
                expression=expression,
                covers=covers,
                deferred=tuple(deferred),
                table=table,
            )
        if result.minimum is not None and result.maximum is not None:
            self.check(result.minimum, result.maximum)
        return result

    def covers(self, end: Time, previous: Time) -> bool:
        """Prove coverage with exact identities or the common source-range rule."""
        if end is previous or (
            isinstance(end, RuntimeEnd) and any(item is previous for item in end.covers)
        ):
            return True
        lower, _ = difference_limits(
            time_expression(self.prog, end), time_expression(self.prog, previous)
        )
        return lower is not None and lower >= 0

    def snapshot(self, value: RuntimeEnd) -> RuntimeEnd:
        """Copy a live register so later writes cannot change this end.

        A table has no register to overwrite and is returned unchanged.
        """
        if isinstance(value.storage, CycleTable):
            return value
        register = self.allocate()
        self.operations.append(
            WriteRegOp(dst=register, lhs=value.register, op="+", rhs=value.offset)
            if value.offset
            else WriteReg(dst=register, src=value.register)
        )
        return replace(value, storage=TimeOperand(register))

    def add(self, a: Time, b: Time, *, target: str | None = None) -> RuntimeEnd:
        if isinstance(b, QickParam) and not b.is_sweep():
            b = b.start
        table = self._pointwise((self._known_cycles(a), self._known_cycles(b)), sum)
        if table is not None:
            return self._table_result(a, "+", b, table)
        left = a if isinstance(a, RuntimeEnd) else self.cycles(a)
        if left.minimum == left.maximum == 0:
            return self.capture(b)
        if isinstance(b, (float, int)):
            amount = round(b * get_fclk(self.prog))
            if amount == 0:
                return left
            return self.op(
                left,
                "+",
                amount,
                limits=self._sum_limits(left, amount),
                target=target,
            )
        right = self.capture(b)
        if right.minimum == right.maximum == 0:
            return left
        return self.op(
            left,
            "+",
            right,
            limits=self._sum_limits(left, right),
            target=target,
        )

    def subtract(self, a: Time, b: Time) -> RuntimeEnd:
        if isinstance(b, QickParam) and not b.is_sweep():
            b = b.start
        table = self._pointwise(
            (self._known_cycles(a), self._known_cycles(b)), lambda row: row[0] - row[1]
        )
        if table is not None:
            return self._table_result(a, "-", b, table)
        left = self.capture(a)
        if isinstance(b, (float, int)):
            amount = round(b * get_fclk(self.prog))
            return self.op(left, "-", amount, limits=self._sum_limits(left, -amount))
        right = self.capture(b)
        return self.op(
            left,
            "-",
            right,
            limits=self._sum_limits(left, right, subtract=True),
        )

    def _table_result(
        self, a: Time, operator: str, b: Time, table: CycleTable
    ) -> RuntimeEnd:
        """Wrap a + b or a - b, already combined as table, without instructions."""
        left, right = self.capture(a), self.capture(b)
        # Adding zero keeps the other end itself, so native ADC rounding still
        # finds the table it came from. A plain constant has none to keep.
        if operator == "+":
            for zero, kept in ((left, right), (right, left)):
                if zero.minimum == zero.maximum == 0 and isinstance(
                    self._known_cycles(kept), CycleTable
                ):
                    return kept
        return self._operation_result(
            left,
            operator,
            right,
            limits=self._sum_limits(left, right, subtract=operator == "-"),
            storage=table,
        )

    def maximum(self, a: Time, b: Time, *, target: str | None = None) -> Time:
        """Join two ends through the common N-way recipe planner."""
        return self.join((a, b), target=target)

    def _select(
        self, left: RuntimeEnd, right: RuntimeEnd, *, maximum: bool, target: str | None
    ) -> RuntimeEnd:
        left, right = self.cycles(left), self.cycles(right)
        target = self.prog.writable_time_target(target)
        if target == right.register:
            left, right = right, left
        lower, upper = difference_limits(
            runtime_expression(left), runtime_expression(right)
        )
        safe = (
            lower is not None
            and upper is not None
            and -(2**31) <= lower <= upper <= LIMIT
        )
        if not safe:
            return self._masked_select(left, right, maximum=maximum, target=target)
        destination = self.allocate() if target is None else target
        self.operations.append(
            AsmInst(
                inst={
                    "CMD": "TEST",
                    "OP": f"{self.prog._get_reg(left.register)} - {self.prog._get_reg(right.register)}",
                    "UF": "1",
                },
                addr_inc=1,
            )
        )
        if destination != left.register:
            self.operations.append(WriteReg(dst=destination, src=left.register))
        self.operations.append(
            AsmInst(
                inst={
                    "CMD": "REG_WR",
                    "DST": self.prog._get_reg(destination),
                    "SRC": "op",
                    "OP": self.prog._get_reg(right.register),
                    "IF": "S" if maximum else "NS",
                },
                addr_inc=1,
            )
        )
        return RuntimeEnd(
            destination,
            expression=choose_time(
                runtime_expression(left), runtime_expression(right), maximum=maximum
            ),
        )

    @staticmethod
    def _sum_limits(
        left: RuntimeEnd, right: RuntimeEnd | int, *, subtract: bool = False
    ) -> tuple[int | None, int | None]:
        rhs = (
            runtime_expression(right)
            if isinstance(right, RuntimeEnd)
            else TimeVariable(right)
        )
        expression = add_time(
            runtime_expression(left), scale_time(rhs, -1) if subtract else rhs
        )
        lower, upper = expression_limits(expression)
        return None if lower is None else math.ceil(
            lower
        ), None if upper is None else math.floor(upper)

    def _masked_select(
        self, left: RuntimeEnd, right: RuntimeEnd, *, maximum: bool, target: str | None
    ) -> RuntimeEnd:
        """Select signed words without trusting an overflowing subtraction sign."""
        destination = self.allocate() if target is None else target
        delta, signs, mask = (self.scratch(index) for index in range(3))
        x, y = left.register, right.register

        def emit(dst: str, a: str, operator: str, b: str | int) -> None:
            rhs = f"#{b}" if isinstance(b, int) else self.prog._get_reg(b)
            self.operations.append(
                AsmInst(
                    inst={
                        "CMD": "REG_WR",
                        "DST": self.prog._get_reg(dst),
                        "SRC": "op",
                        "OP": f"{self.prog._get_reg(a)} {operator} {rhs}",
                    },
                    addr_inc=1,
                )
            )

        emit(delta, x, "-", y)
        emit(signs, x, "^", y)
        emit(mask, x, "^", delta)
        emit(mask, mask, "AND", signs)
        emit(mask, mask, "^", delta)
        # ASR counts are four-bit hardware operands.
        for shift in (15, 15, 1):
            emit(mask, mask, "ASR", shift)
        if not maximum:
            emit(mask, mask, "^", -1)
        emit(delta, x, "^", y)
        emit(delta, delta, "AND", mask)
        emit(destination, x, "^", delta)
        return RuntimeEnd(
            destination,
            expression=choose_time(
                runtime_expression(left), runtime_expression(right), maximum=maximum
            ),
        )

    def native_boundary(self, end: Time) -> Time:
        """Recover the channel end in us for a native auto delay.

        Keep a whole table unrounded until the offset is added. For an
        independent cycle origin, replace only the table's ceil with nearest.
        """
        if not isinstance(end, RuntimeEnd) or end.native is None:
            return end
        tail = end.native
        if tail.rounded is None:
            return tail.elapsed
        correction = add_unrounded_us(tail.nearest(self.prog), -tail.rounded)
        return self.add(end, correction)

    def named_boundary(self, end: Time) -> Time:
        """Ceil the physical generator end for a named follower in us.

        Keep an independent origin in cycles and adjust only its table portion.
        A bounded result outside signed32 raises ValueError.
        """
        if not isinstance(end, RuntimeEnd) or end.native is None:
            return end
        tail = end.native
        aligned = ceil_table(self.prog, tail.elapsed)
        if tail.rounded is None:
            return self.capture(aligned)
        return self.add(end, add_unrounded_us(aligned, -tail.rounded))

    def _debit_scalar(self, end: float, debit: CycleTable) -> Time:
        # Round only after subtracting so a named follower can still ceil
        # the physical end and a native follower can use nearest.
        clock = get_fclk(self.prog)
        elapsed = TableParam(
            debit.loop, [max(0.0, end - n / clock) for n in debit.words]
        )
        if elapsed.maxval() <= 0:
            return 0.0
        return replace(self.capture(elapsed), native=NativeTail(None, elapsed))

    def debit_channel(self, end: Time, advance: Time, *, generator: bool) -> Time:
        """Debit whole cycles, retaining a native table's fractional remainder.

        Clamp at the new reference pointwise. An independent runtime origin
        can absorb the subtraction only when no point crosses the reference.
        """
        if (
            generator
            and not isinstance(end, RuntimeEnd)
            and (not isinstance(end, QickParam) or not end.is_sweep())
        ):
            debit = self._known_cycles(advance)
            if isinstance(debit, CycleTable):
                scalar = end.start if isinstance(end, QickParam) else end
                return self._debit_scalar(scalar, debit)
        return self._debit_cycles(end, advance)

    def _debit_cycles(self, end: Time, advance: Time) -> Time:
        if isinstance(advance, TableParam):
            end = self.capture(end)
        remaining = self.floor(end, advance)
        if (
            not isinstance(end, RuntimeEnd)
            or end.native is None
            or not isinstance(remaining, RuntimeEnd)
        ):
            return remaining
        if end.native.rounded is not None:
            if remaining.minimum is None or remaining.minimum <= 0:
                return remaining
            return replace(remaining, native=end.native)
        debit = self._known_cycles(advance)
        if debit is None:
            return remaining
        clock = get_fclk(self.prog)
        offset = (
            TableParam(debit.loop, debit.words) / clock
            if isinstance(debit, CycleTable)
            else debit / clock
        )
        tail = end.native.extend(-offset)
        if tail is None:
            return remaining
        values = [max(0.0, value) for value in tail.elapsed.values]
        return replace(
            remaining, native=NativeTail(None, TableParam(tail.elapsed.loop, values))
        )

    def repeat_store(self, end: Time) -> RuntimeEnd:
        """Initialize a writable loop register directly from the entry time.

        Return a nonnegative tail bounded by that entry. Propagate register
        exhaustion and time conversion errors before translating the loop.
        """
        original = self.place(self.capture(end))
        register = self.prog.add_reg()
        if original.register == "s0":
            self.operations.append(WriteReg(dst=register, src=original.offset))
        elif original.offset:
            self.operations.append(
                WriteRegOp(
                    dst=register, lhs=original.register, op="+", rhs=original.offset
                )
            )
        else:
            self.operations.append(WriteReg(dst=register, src=original.register))
        return RuntimeEnd.bounded(register, 0, original.maximum)

    def debit_store(self, end: RuntimeEnd, advance: Time) -> None:
        """Subtract advance from a writable Repeat store, clamping at zero.

        The caller owns the placed store. Only the write reads the result, so
        it must not enter the floor cache or retain plan-local temporaries.
        """
        before = self.reserved.copy()
        remaining = self.cycles(self._floor(end, advance))
        self.operations.append(WriteReg(dst=end.register, src=remaining.register))
        self._release(self.reserved - before)

    def floor(self, end: Time, advance: Time) -> Time:
        key = (id(end), id(advance))
        if key not in self.floors:
            self.floors[key] = (end, advance, self._floor(end, advance))
        return self.floors[key][2]

    def _floor(self, end: Time, advance: Time) -> Time:
        if (
            isinstance(end, RuntimeEnd)
            and isinstance(advance, RuntimeEnd)
            and isinstance(end.storage, TimeOperand)
            and isinstance(advance.storage, TimeOperand)
            and end.register == advance.register
        ):
            return max(0, end.offset - advance.offset) / get_fclk(self.prog)
        if end is advance or (
            isinstance(advance, RuntimeEnd)
            and any(item is end for item in advance.covers)
        ):
            return 0.0
        if (
            not isinstance(end, RuntimeEnd)
            and not isinstance(advance, RuntimeEnd)
            and not _needs_cycles(end, advance)
        ):
            return self.maximum(0.0, end - advance)
        limits = optional_time_bounds(self.prog, end)
        advance_limits = optional_time_bounds(self.prog, advance)
        if (
            limits is not None
            and advance_limits is not None
            and limits[1] <= advance_limits[0] + 1e-12
        ):
            return 0.0
        _, remaining_upper = difference_limits(
            time_expression(self.prog, end), time_expression(self.prog, advance)
        )
        if remaining_upper is not None and remaining_upper <= 0:
            return 0.0
        delta = self.subtract(end, advance)
        # A register difference is a fresh temporary, so the maximum may reuse it.
        target = None if isinstance(delta.storage, CycleTable) else delta.register
        return self.maximum(0.0, delta, target=target)

    def translate(self, prog) -> None:
        previous = prog._timeline_math_active
        prog._timeline_math_active = True
        try:
            for operation in self.operations:
                # Control lowering owns s15/flags, not compiler time storage.
                self.prog._timeline_math_active = not (
                    isinstance(operation, AsmInst) and operation.inst["CMD"] == "TEST"
                )
                operation.translate(prog)
        finally:
            prog._timeline_math_active = previous
