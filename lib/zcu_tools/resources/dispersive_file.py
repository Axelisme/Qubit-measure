"""Typed zcu.dispersive v1 files; storage validation is not a physical fit check."""

from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    TypeAdapter,
    field_validator,
)

from ._analysis_file import load_file, save_file
from .analysis_source import AnalysisSource


class DispersiveParams(BaseModel):
    """Partial dispersive fit data, with no positivity/completeness requirement.

    g is charge-mode coupling in GHz; bare_rf is bare resonator frequency in
    GHz. Either can be null or absent when unknown.
    Finite numbers only; booleans and numeric strings are rejected.
    """

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    g: float | None = None
    bare_rf: float | None = None


class DispersiveFile(BaseModel):
    """A zcu.dispersive v1 document.

    format identifies this artifact; version is strictly integer 1, not bool or
    float. params contains partial fit values; source is required provenance.
    No extra envelope fields are accepted. This represents unknowns, not an
    analysis-ready fit. Callers must supply all four envelope fields.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    format: Literal["zcu.dispersive"]
    version: StrictInt = Field(ge=1, le=1)
    params: DispersiveParams
    source: AnalysisSource


class DispersiveParamsView(BaseModel):
    """Read projection with a GHz resonator seed and deferred coupling validation.

    bare_rf is a nullable finite GHz seed. g retains opaque JSON until require_g
    is called. Unknown parameter keys are ignored, including the
    plot_transitions annotations of older files.
    """

    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)
    g: JsonValue = None
    bare_rf: float | None = None

    def require_g(self) -> float:
        """Return finite coupling in GHz; missing, null or invalid g raises ValueError."""
        if self.g is None:
            raise ValueError("params.g is required")
        try:
            return TypeAdapter(
                float, config=ConfigDict(strict=True, allow_inf_nan=False)
            ).validate_python(self.g)
        except ValueError as error:
            raise ValueError(f"params.g: {error}") from error


class DispersiveFileView(BaseModel):
    """Artifact read projection; strict format/version, optional provenance.

    params validates the resonator seed, deferring g until require_g. source is None
    when absent or unparseable, including timezone-free timestamps. Parseable
    source text is preserved. Unknown envelope fields are ignored.
    """

    model_config = ConfigDict(strict=True, extra="ignore")
    format: Literal["zcu.dispersive"]
    version: StrictInt = Field(ge=1, le=1)
    params: DispersiveParamsView
    source: AnalysisSource | None = None

    @field_validator("source", mode="before")
    @classmethod
    def optional_source(cls, value: object) -> AnalysisSource | None:
        """Keep parseable evidence; unrelated malformed provenance stays unknown."""
        try:
            return AnalysisSource.model_validate(value, extra="ignore")
        except ValueError:
            return None


def load_dispersive_file(path: Path) -> DispersiveFileView:
    """Read exact path as zcu.dispersive v1 without changing it.

    Raise ValueError for invalid JSON/schema, FileNotFoundError for missing
    files; other I/O errors propagate. Unknown values stay null/absent and no
    source metadata or physical completeness is inferred. Missing/unparseable
    source, including naive timestamps, becomes None. Unknown keys are ignored.
    Coupling g is validated only when params.require_g() is called.
    """
    return load_file(path, DispersiveFileView)


def save_dispersive_file(
    path: Path, document: DispersiveFile | DispersiveFileView
) -> None:
    """Validate and atomically replace exact path; its parent must exist.

    Preserve explicit nulls, omitted content fields and source strings. Fixed format/version are always written. ValueError rejects
    invalid input before I/O. I/O failures propagate, retaining the old file
    before replacement and cleaning the sibling temporary. No multiwriter lock,
    cross-file transaction or power-loss durability is provided.
    """
    validated = DispersiveFile.model_validate(document.model_dump(exclude_unset=True))
    save_file(path, validated, DispersiveFile)
