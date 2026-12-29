"""Missing recipe parameters."""

from dataclasses import dataclass

from zcu_tools.mcp.measure.recipe_form import RecipeFormError


@dataclass(frozen=True)
class MissingParameter:
    """One missing tool parameter and the instruction for supplying it.

    parameter is the public keyword name; reason explains the absent required source
    or input. Both strings must be non-empty. Construction raises ValueError with
    "missing parameters must contain non-empty names and reasons" if either is empty.
    """

    parameter: str
    reason: str

    def __post_init__(self) -> None:
        if not self.parameter or not self.reason:
            raise ValueError(
                "missing parameters must contain non-empty names and reasons"
            )


class RecipeNeedsParameters(Exception):
    """End a recipe with a needs_parameters receipt instead of a GUI failure.

    missing must be a non-empty tuple of MissingParameter values with non-empty
    strings. The same tuple is exposed as missing. Invalid declarations raise
    ValueError; the exception does not close a generator or perform a GUI action.
    parameter_errors optionally retains complete owner cfg diagnostics with typed
    paths; empty means an author-declared missing tool input, not cfg preflight.
    """

    def __init__(
        self,
        missing: tuple[MissingParameter, ...],
        *,
        parameter_errors: tuple[RecipeFormError, ...] = (),
    ) -> None:
        if not missing or any(
            not item.parameter or not item.reason for item in missing
        ):
            raise ValueError(
                "missing parameters must contain non-empty names and reasons"
            )
        self.missing = missing
        self.parameter_errors = parameter_errors
        super().__init__(
            "; ".join(f"{item.parameter}: {item.reason}" for item in missing)
        )
