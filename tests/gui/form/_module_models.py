"""Synthetic tagged module input for core source and editing contracts."""

from typing import Annotated, Literal

from pydantic import Field
from zcu_tools.cfg_model import PulseSpec
from zcu_tools.gui.form import FormModel, InputPolicy
from zcu_tools.gui.form_adapter import ModuleRef


class KeyRef(FormModel):
    """A tagged branch whose name is a literal key, never an expression."""

    kind: Literal["ref"] = "ref"
    name: Annotated[str, InputPolicy(expression=False)]


class KeyPulseSpec(PulseSpec):
    """A pulse with a literal child reference and no inline waveform branch."""

    waveform: str


type SyntheticModuleInput = Annotated[
    ModuleRef | KeyPulseSpec, Field(discriminator="type")
]
