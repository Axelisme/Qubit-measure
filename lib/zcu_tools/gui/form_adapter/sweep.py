"""Signed sweep coordinates, sampling and switching between the four forms."""

import math
from collections.abc import Mapping
from functools import cached_property
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from zcu_tools.gui.form import (
    Display,
    FormCommandContext,
    FormCommandError,
    FormCommandSnapshot,
    FormConversionError,
    FormConversionResult,
    FormModel,
    InputConverter,
    InputDefault,
    field_error,
)
from zcu_tools.gui.form.commands import ReadonlyFormInput


def _step_count(span: float, step: float) -> int:
    if span == 0:
        if step != 0:
            raise ValueError("A zero span requires step=0 for a single point")
        return 1
    if step == 0 or (step > 0) != (span > 0):
        raise ValueError("Step must be nonzero and have the same direction as span")
    quotient = span / step
    if not math.isfinite(quotient):
        raise ValueError("Span / step must be finite")
    nearest = round(quotient)
    # Relative tolerance only repairs almost-integral quotients, not ordinary
    # nondivisible spans. This matches the native sweep consistency tolerance.
    if math.isclose(quotient, nearest, rel_tol=1e-9, abs_tol=0):
        quotient = nearest
    if quotient < 1:
        raise ValueError("Step must not exceed a nonzero span")
    return math.floor(quotient) + 1


class LinRange(FormModel):
    """Range + Expts in caller units, including descending sweeps.

    kind selects the branch. start/stop are finite endpoints; n is a positive
    count. Native consistency (including single points) belongs to cfg lowering.
    """

    kind: Annotated[Literal["linrange"], Display(hidden=True)] = "linrange"
    start: float
    stop: float
    n: Annotated[int, Display(label="Expts")] = Field(ge=1)


class CenterSpan(FormModel):
    """Center + Expts; span is signed full width, never halfwidth.

    kind selects the branch; center is the finite midpoint in caller units,
    span is stop minus start; n is a positive count. No old-mode cache exists.
    """

    kind: Annotated[Literal["center"], Display(hidden=True)] = "center"
    center: float
    span: float
    n: Annotated[int, Display(label="Expts")] = Field(ge=1)

    @property
    def start(self) -> float:
        """Return the effective first endpoint in caller units."""
        return self.center - self.span / 2

    @property
    def stop(self) -> float:
        """Return the effective final endpoint in caller units."""
        return self.center + self.span / 2


class StepRange(FormModel):
    """Range + Step; validation projects stop, without changing authored input.

    kind selects the branch. start/stop are finite caller-unit endpoints; step is
    signed. A nonzero interval needs a same-direction step no larger than itself.
    Zero span requires step=0. Effective stop preserves start and the given step;
    n uses floor(span/step)+1, repairing near integers with relative 1e-9 tolerance.
    """

    kind: Annotated[Literal["linrange_step"], Display(hidden=True)] = "linrange_step"
    start: float
    stop: float
    step: float

    @model_validator(mode="after")
    def _effective_stop(self) -> Self:
        try:
            count = self.n
        except ValueError as exc:
            raise field_error(("step",), str(exc)) from exc
        self.stop = self.start + self.step * (count - 1)
        return self

    @cached_property
    def n(self) -> int:
        """Return the validated count, retained before endpoint projection."""
        # Subtracting projected endpoints at a large offset can lose a step.
        return _step_count(self.stop - self.start, self.step)


class StepCenter(FormModel):
    """Center + Step; validation projects the effective midpoint and signed span.

    kind selects the branch. center/span are finite caller-unit coordinates;
    span is full width; step is signed. StepRange's sampling rules apply.
    Projection preserves the authored first endpoint, never centers a shortened
    interval on the authored midpoint. FormInput still holds the authored fields.
    """

    kind: Annotated[Literal["center_step"], Display(hidden=True)] = "center_step"
    center: float
    span: float
    step: float

    @model_validator(mode="after")
    def _effective_coordinates(self) -> Self:
        try:
            count = self.n
        except ValueError as exc:
            raise field_error(("step",), str(exc)) from exc
        start = self.start
        self.span = self.step * (count - 1)
        self.center = start + self.span / 2
        return self

    @property
    def start(self) -> float:
        """Return the effective first endpoint in caller units."""
        return self.center - self.span / 2

    @property
    def stop(self) -> float:
        """Return the effective final endpoint in caller units."""
        return self.center + self.span / 2

    @cached_property
    def n(self) -> int:
        """Return the validated count, retained before coordinate projection."""
        return _step_count(self.span, self.step)


# Coordinate pair and sampling field of each stored kind.
_FIELDS = {
    "linrange": ("start", "stop", "n"),
    "center": ("center", "span", "n"),
    "linrange_step": ("start", "stop", "step"),
    "center_step": ("center", "span", "step"),
}


def _number(context: FormCommandContext, name: str) -> float:
    """Evaluate one typed field; NaN marks a missing or unusable value."""
    try:
        value = context.evaluate((name,))
    except FormCommandError:
        return math.nan
    return value if isinstance(value, (int, float)) else math.nan


def _switch(
    raw: Mapping[str, JsonValue], source: str, target: str, context: FormCommandContext
) -> dict[str, JsonValue]:
    """Return target's fields computed from raw, omitting those without a value.

    Fields that both kinds share and the switch does not recompute stay as
    typed. NaN passes through the arithmetic, so a field depending on an
    unusable value is itself not finite and stays empty.
    """
    x, y, sampling = _FIELDS[source]
    to_x, to_y, to_sampling = _FIELDS[target]
    first, second = _number(context, x), _number(context, y)
    if x == "center":
        start, stop, span = first - second / 2, first + second / 2, second
    else:
        start, stop, span = first, second, second - first
    computed: dict[str, float] = {}
    if to_sampling != sampling:
        size = _number(context, sampling)
        try:
            if to_sampling == "step":
                # Only one point fits a zero span, and one point fits only that.
                single = 0 if size == 1 else math.nan
                computed["step"] = single if span == 0 else span / (size - 1)
            else:
                computed["n"] = _step_count(span, size)
                # Expts scans to its stop, so it takes the last scanned point.
                span = size * (computed["n"] - 1)
                stop = start + span
        except (ValueError, ArithmeticError):
            pass
    if to_x != x or "n" in computed:
        ends = (start / 2 + stop / 2, span) if to_x == "center" else (start, stop)
        computed |= zip((to_x, to_y), ends, strict=True)
    kept = {name: raw[name] for name in _FIELDS[target] if name in raw}
    return {
        "kind": target,
        **{name: value for name, value in kept.items() if name not in computed},
        **{name: value for name, value in computed.items() if math.isfinite(value)},
    }


def sweep_converter(models: tuple[type[FormModel], ...]) -> InputConverter:
    """Switch between the supplied sweep models, keeping the scanned points.

    Models are the four sweep branches or their generated subclasses. Every
    switch succeeds: target fields are computed from evaluated numbers, and one
    whose inputs are missing or invalid stays empty. Fields taking no part keep
    their typed input. Selecting the active branch preserves its complete
    draft; null disables it. Unknown selections raise FormConversionError.
    """
    kinds = {model.model_fields["kind"].default: model for model in models}

    def convert(
        old: FormCommandSnapshot,
        selection: ReadonlyFormInput,
        context: FormCommandContext,
    ) -> FormConversionResult:
        if selection is None:
            return FormConversionResult(None, None)
        kind = selection.get("kind") if isinstance(selection, Mapping) else None
        if not isinstance(kind, str) or kind not in kinds:
            raise FormConversionError("Sweep selection must identify a declared branch")
        raw = old.copy_input()
        if old.structure is None or not isinstance(raw, dict):
            return FormConversionResult(kinds[kind], {"kind": kind})
        if old.structure is not kinds[kind]:
            source = old.structure.model_fields["kind"].default
            raw = _switch(raw, source, kind, context)
        return FormConversionResult(kinds[kind], raw)

    return InputConverter(convert)


def _fresh_sweep() -> JsonValue:
    return {"kind": "linrange"}


SweepInput = Annotated[
    LinRange | CenterSpan | StepRange | StepCenter,
    Field(discriminator="kind"),
    Display(selector="menu"),
    InputDefault(_fresh_sweep),
    sweep_converter((LinRange, CenterSpan, StepRange, StepCenter)),
]
"""Four sweep branches; fresh handwritten fields start with Range + Expts defaults."""
