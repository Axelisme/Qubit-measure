"""The persistence declaration of a Native major-4 experiment."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Variable
from zcu_tools.resources.entry import SaveContext, default_save_stem

from .result_data import BaseResult, declared_array_names

ResultT = TypeVar("ResultT")
CfgT = TypeVar("CfgT", bound=ConfigBase)


@dataclass(frozen=True, kw_only=True)
class RunSpec(Generic[ResultT, CfgT]):
    """Declare one experiment's identity, typed Result/cfg and save options.

    tag is the persistent experiment name, matching historical metadata.
    result_type is a BaseResult subclass; cfg_type is the concrete ConfigBase
    subclass, with cfg_schema_version in ASCII major.minor form. Neither
    version nor tag is inferred from the path. save_stem receives captured
    SaveContext and returns the filename stem, to which SaveLayout adds the run ID.

    Choose labber_variables to filter Native keys in save order, or supply
    labber_builder(result) to derive channels, not both. The builder takes
    a Result in memory units and returns Variables in export units.
    labber_layout declares common or independent export grids.
    These options do not affect the Native arrays or invoke Labber on save_run.

    Invalid versions, conflicting export options and labber_variables that the
    Result does not declare raise ValueError.
    """

    tag: str
    result_type: type[ResultT]
    cfg_type: type[CfgT]
    cfg_schema_version: str = "1.0"
    save_stem: Callable[[SaveContext], str] = default_save_stem
    labber_layout: Literal["common", "independent"] = "common"
    labber_variables: tuple[str, ...] | None = None
    labber_builder: Callable[[ResultT], Mapping[str, Variable]] | None = None

    def __post_init__(self) -> None:
        if not issubclass(self.result_type, BaseResult):
            raise TypeError("RunSpec.result_type must be a BaseResult subclass")
        if not self.tag:
            raise ValueError("RunSpec.tag must be nonempty")
        if re.fullmatch(r"[0-9]+\.[0-9]+", self.cfg_schema_version) is None:
            raise ValueError(
                f"cfg_schema_version must be major.minor, got {self.cfg_schema_version!r}"
            )
        if self.labber_layout not in {"common", "independent"}:
            raise ValueError("labber_layout must be common or independent")
        if self.labber_variables is not None:
            if self.labber_builder is not None:
                raise ValueError(
                    "labber_variables and labber_builder are mutually exclusive"
                )
            if not self.labber_variables or len(set(self.labber_variables)) != len(
                self.labber_variables
            ):
                raise ValueError("labber_variables must be nonempty with unique names")
            unknown = set(self.labber_variables) - declared_array_names(
                self.result_type
            )
            if unknown:
                raise ValueError(f"labber_variables not declared: {sorted(unknown)}")
