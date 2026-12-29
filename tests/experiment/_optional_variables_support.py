"""Synthetic sweep with an optional diagnostic on a separate grid."""

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult, DataMeta, RunRecord, RunSpec

from tests._native_support import native_metadata


class DiagnosticCfg(ConfigBase):
    name: str = "optional diagnostics"


@dataclass(frozen=True)
class DiagnosticResult(BaseResult):
    points: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    signal: Annotated[
        NDArray[np.complex128], DataMeta("data", dims=("Time",), unit="V")
    ]
    diagnostics: Annotated[
        NDArray[np.float64] | None,
        DataMeta("diagnostics", dims=("Time", "Statistic"), unit="a.u."),
    ] = None


def diagnostic_spec() -> RunSpec[DiagnosticResult, DiagnosticCfg]:
    return RunSpec(
        result_type=DiagnosticResult,
        cfg_type=DiagnosticCfg,
        tag="test/optional-diagnostics",
    )


def diagnostic_record(*, present: bool) -> RunRecord[DiagnosticCfg, DiagnosticResult]:
    return RunRecord(
        cfg=DiagnosticCfg(),
        result=DiagnosticResult(
            np.array([1.0, 2.0]),
            np.array([1 + 2j, 3 - 4j]),
            np.array([[2.0, 10.0], [3.0, 16.0]]) if present else None,
        ),
        metadata=native_metadata("test/optional-diagnostics").model_dump(mode="json"),
    )
