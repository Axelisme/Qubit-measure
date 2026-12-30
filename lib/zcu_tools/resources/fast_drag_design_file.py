"""Entry-scoped FAST-DRAG design records, JSON codec and naming.

ADR-0072 keeps the persisted design in resources and the solver in analysis.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FastDragAvoidLine(BaseModel):
    """One avoid window; invalid fields raise ValueError.

    freq_mhz: finite transition frequency in MHz, or a signed offset in MHz
        when the design carrier is zero.
    half_width_mhz: finite, nonnegative window half-width in MHz.
    weight: finite, nonnegative, dimensionless relative window weight.
    photons: integer 1 or 2, selecting the envelope or its square.
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )
    freq_mhz: float
    half_width_mhz: float = Field(ge=0)
    weight: float = Field(ge=0)
    photons: int = Field(ge=1, le=2)


class FastDragDesignSource(BaseModel):
    """Authored provenance; invalid fields raise ValueError.

    created_at: extended ISO 8601 creation timestamp with Z or ±HH:MM.
        The caller supplies the text and storage preserves it verbatim.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    created_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}"
        r"(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
    )

    @field_validator("created_at")
    @classmethod
    def _check_calendar(cls, value: str) -> str:
        datetime.fromisoformat(value)
        return value


class FastDragDesignFile(BaseModel):
    """Stored inputs and coefficients for one design; invalid fields raise ValueError.

    format: fixed identifier 'zcu.fast_drag_design'.
    version: fixed integer 1. Both header fields default on construction.
    duration_ns: positive finite waveform duration in ns.
    design_carrier_mhz: finite, nonnegative design carrier in MHz; zero means
        avoid frequencies are relative offsets.
    avoid: ordered avoid windows, empty if there are none.
    i_weights: one to seven finite, dimensionless I weights in harmonic order,
        starting at the fundamental. Negative weights are allowed.
    beta_ns: finite signed derivative coefficient in ns for Q.
    source: caller-supplied creation timestamp; not inferred from the path.
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )
    format: Literal["zcu.fast_drag_design"] = "zcu.fast_drag_design"
    version: int = Field(default=1, ge=1, le=1)
    duration_ns: float = Field(gt=0)
    design_carrier_mhz: float = Field(ge=0)
    avoid: tuple[FastDragAvoidLine, ...]
    i_weights: tuple[float, ...] = Field(min_length=1, max_length=7)
    beta_ns: float
    source: FastDragDesignSource


def load_fast_drag_design_file(path: Path) -> FastDragDesignFile:
    """Read v1 JSON from the exact UTF-8 path without creating or changing files.

    Missing, invalid or unknown fields raise ValueError with the field name.
    Invalid JSON also raises ValueError; filesystem errors propagate.
    """
    design = FastDragDesignFile.model_validate_json(path.read_text(encoding="utf-8"))
    # Authoring defaults do not make the on-disk format and version optional.
    for field in ("format", "version"):
        if field not in design.model_fields_set:
            raise ValueError(f"{path}: missing {field}")
    return design


def save_fast_drag_design_file(
    directory: Path, base_name: str, design: FastDragDesignFile
) -> Path:
    """Create UTF-8 v1 JSON in directory under a free name and return its path.

    The stem is base_name or its first free suffix (_2, _3, ...); existing files
    never change. Missing directories are made. Invalid records raise ValueError
    before I/O. Other I/O errors propagate; the writer removes its sibling
    temporary file on success or failure.
    """
    validated = FastDragDesignFile.model_validate(design.model_dump())
    payload = validated.model_dump_json(indent=2) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=directory,
        prefix=f".{base_name}.",
        suffix=".tmp",
    ) as stream:
        stream.write(payload)
        stream.flush()

        def publish(name: str) -> bool:
            # Link the complete file without replacing an existing destination.
            try:
                (directory / f"{name}.json").hardlink_to(stream.name)
            except FileExistsError:
                return False
            return True

        return directory / f"{create_with_free_name(base_name, publish)}.json"


def default_fast_drag_name(duration_ns: float, design_carrier_mhz: float) -> str:
    """Format validated duration (ns) and carrier (MHz) as a shared stem.

    Round duration to two places and carrier to three, using p for the decimal
    point. The result has no extension. This function does not reserve a name.
    """
    return f"fast_drag_{duration_ns:.2f}ns_{design_carrier_mhz:.3f}MHz".replace(
        ".", "p"
    )


def create_with_free_name(base_name: str, create: Callable[[str], bool]) -> str:
    """Create under base_name or its first free suffix (_2, _3, ...); return the name.

    create(name) returns False when name is taken, leaving its owner unchanged.
    Its exceptions propagate and end the search.
    """
    name, suffix = base_name, 2
    while not create(name):
        name, suffix = f"{base_name}_{suffix}", suffix + 1
    return name
