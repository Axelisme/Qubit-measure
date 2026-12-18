"""DAC full-scale fractions in a.u., constrained to [-1, 1]."""

from typing import Annotated

from pydantic import Field

DAC_FULL_SCALE_GAIN = 1.0
"""Positive limit of the signed DAC gain range, as a full-scale fraction."""

Gain = Annotated[float, Field(ge=-DAC_FULL_SCALE_GAIN, le=DAC_FULL_SCALE_GAIN)]
"""Finite DAC full-scale fraction in a.u.; both -1 and 1 are accepted."""
