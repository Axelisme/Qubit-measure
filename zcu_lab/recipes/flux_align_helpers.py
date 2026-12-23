"""Analysis inputs shared by the flux-map recipes."""

from typing import Annotated, Literal, TypeAlias

from pydantic import Field
from zcu_tools.mcp.measure.recipe_api import Keep

IntegerGuess: TypeAlias = Annotated[
    float | None | Keep,
    Field(
        description="Set Analyze › Integer-flux guess in the flux device's unit; omit to use this Run's calibration, null draws only the map."
    ),
]
HalfGuess: TypeAlias = Annotated[
    float | None | Keep,
    Field(
        description="Set Analyze › Half-flux guess in the flux device's unit; omit to use this Run's calibration, null draws only the map."
    ),
]
AutoAlign: TypeAlias = Annotated[
    bool | Keep,
    Field(
        description="Set Analyze › Auto align; false uses the guesses as the half and integer flux without searching. Omit for true."
    ),
]
AlignOn: TypeAlias = Annotated[
    Literal["iq", "magnitude"] | Keep,
    Field(
        description="Set Analyze › Align on, the signal Auto align compares: iq (Complex IQ) or magnitude, for a readout phase that drifts during the scan. Omit for iq. The figure does not change."
    ),
]
AlignmentFailure: TypeAlias = Annotated[
    str | None,
    Field(
        description="Why Auto align found no half or integer flux; null when both were found or a guess was missing. The data is saved, so repeat only the analysis with other guesses or auto_align=false."
    ),
]
