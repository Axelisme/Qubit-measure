"""FAST-DRAG shape to editable waveform recipe conversion (ADR-0072)."""

import math
from collections.abc import Callable, Collection, Sequence

from ._waveform_data import ArbWaveformError
from ._waveform_formula import FormulaRecipe, FormulaSegment
from .fast_drag_design_file import unique_fast_drag_name


def fast_drag_formula_recipe(
    *, i_weights: Sequence[float], beta_ns: float, duration_ns: float
) -> FormulaRecipe:
    """Build a one-segment FAST-DRAG recipe at 10,000 samples per µs.

    Supply one to seven finite I weights starting at the fundamental, with
    at least one nonzero weight. beta_ns is the finite, signed derivative
    coefficient for Q, in ns. duration_ns is the positive, finite length in
    ns. Invalid inputs or a density grid above the sample limit raise ValueError.

    The formula uses time in µs. Rendering scales I and Q together to a
    unit magnitude peak. This builder neither renders nor writes the recipe.
    """
    if not 1 <= len(i_weights) <= 7 or not all(map(math.isfinite, i_weights)):
        raise ValueError("i_weights must contain one to seven finite coefficients")
    if not any(i_weights):
        raise ValueError(
            "i_weights must include a nonzero coefficient for peak normalization"
        )
    if not math.isfinite(beta_ns):
        raise ValueError("beta_ns must be finite")
    if not math.isfinite(duration_ns) or duration_ns <= 0:
        raise ValueError("duration_ns must be finite and positive")

    duration_us = float(duration_ns) / 1000
    beta_fraction = float(beta_ns) / float(duration_ns)
    i_terms: list[str] = []
    q_terms: list[str] = []
    for harmonic, weight in enumerate(i_weights, start=1):
        phase = f"(2*pi*{harmonic}*t/{duration_us!r})"
        i_terms.append(f"({float(weight)!r})*(1-cos{phase})")
        q_terms.append(f"{harmonic}*({float(weight)!r})*sin{phase}")

    i_expression = " + ".join(i_terms)
    q_expression = " + ".join(q_terms)
    formula = f"{i_expression} + I*({beta_fraction!r})*({q_expression})"
    return FormulaRecipe(
        segments=(FormulaSegment(duration=duration_us, formula=formula),),
        normalize="peak",
        render_samples_per_us=10_000,
    )


def register_fast_drag_asset(
    base_name: str, occupied_names: Collection[str], *, create: Callable[[str], object]
) -> str:
    """Write under base_name or the first free suffix (_2, _3, ...) and return it.

    occupied_names is a snapshot of known keys. create receives the candidate
    key and must reject overwrites, raising ArbWaveformError with reason
    data_key_exists for a collision. Retry that failure with the next free
    suffix; propagate all other failures. The writer's result is not used.
    """
    occupied = set(occupied_names)
    while True:
        name = unique_fast_drag_name(base_name, occupied)
        try:
            create(name)
        except ArbWaveformError as exc:
            if exc.reason != "data_key_exists":
                raise
            occupied.add(name)
        else:
            return name
