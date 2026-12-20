"""Layout-independent numeric input codec (ADR-0078).

Canonical physics and its hashes retain the original family-table format.
JSON decoding is confined here; numeric record constructors validate the arrays.
No model builder, routing history, device layout or solver is persisted.
"""

import gzip
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..boundary import TimeBase
from .drive_timing import DriveTiming
from .engine import DriveTrack, EnvelopeSpec, TimelineBatch
from .secular import (
    CoherenceGroup,
    FluxExpansion,
    FluxLevel,
    FluxSchedule,
    FluxTerm,
    FluxWaveform,
    ModelSource,
    SecularDrive,
    SecularModel,
    SegmentShift,
    validate_coherence_groups,
)

FROZEN_PHYSICAL_VERSION = 4
"""Physical decoding contract shared by manifests and standalone inputs.

Bump when fields, units, dtypes, defaults or Engine-input reconstruction change.
This is not SEGMENT_NUMERIC_VERSION: numerical algorithm changes alone do not
change the serialized input contract. Producers own migration after a bump.
"""


@dataclass(frozen=True)
class FrozenInput:
    """Decoded Engine inputs; the caller closes source after use.

    source contains only the enumerated frozen flux levels and a fresh owned
    routing history. Requesting an unlisted level raises KeyError.
    batch preserves original point order and the public record array dtypes.
    """

    source: ModelSource
    batch: TimelineBatch


@dataclass(frozen=True)
class FrozenRecord:
    """Named numeric physics with opaque caller-owned JSON metadata.

    Hash properties reflect the current physical mapping: full identity for
    physical_sha256; oracle_sha256 omits model namespaces and exact zero
    phase references, preserving the numeric identity of zero-reference scenes.
    Writers calculate both; readers verify stored hashes before returning.
    Metadata is stored without interpreting caller fields. It carries no codec
    or solver policy. Constructing/reading a record does not construct a model.
    """

    name: str
    physical: dict[str, object]
    metadata: object = None

    @property
    def physical_sha256(self) -> str:
        return digest(self.physical)

    @property
    def oracle_sha256(self) -> str:
        physical = json.loads(canonical_json(self.physical))
        for model in physical["models"]:
            del model["identity"]
        _omit_zero_phase_references(physical)
        return digest(physical)


def _omit_zero_phase_references(physical: dict[str, Any]) -> None:
    # A metadata-only capture can have no batch. For numeric inputs, [0, 1]
    # denotes precisely the old oscillator origin; nonzero references stay.
    if "batch" in physical:
        for track in physical["batch"]["tracks"]:
            if not _phase_reference_ns(track["phase_reference_ns"]):
                del track["phase_reference_ns"]


def canonical_json(value: object) -> str:
    """Encode deterministic numeric records; reject nonfinite/unsupported values.

    Arrays become nested lists, complex scalars become real/imag objects, keys
    are sorted, and compact separators preserve historical physical hashes.
    """

    def encode(item: object) -> object:
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, complex):
            return {"real": item.real, "imag": item.imag}
        raise TypeError(f"unsupported manifest value: {type(item).__name__}")

    return json.dumps(
        value, default=encode, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value: object) -> str:
    """Return SHA-256 of canonical_json(value), including ordered numeric arrays."""
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def physical_input(
    source: ModelSource, batch: TimelineBatch, *, include_identity: bool = True
) -> dict[str, object]:
    """Snapshot complete Engine physics without evolving or closing source.

    Include scheduled flux levels and the all-zero DC level, initial density,
    optional continuous-flux expansion and slow-envelope subdivisions. With
    include_identity=False, omit model namespaces and exact zero references
    for oracle identity; that projection is not a replay input. Arrays
    follow their public numeric-record dtypes. Registered source shifts and
    routing history are not persisted; batch segment corrections are included.
    Model construction and missing expansion failures propagate.
    """
    levels = sorted(
        {tuple(int(v) for v in row) for row in batch.flux.level}
        | {(0,) * batch.flux.level.shape[1]}
    )
    models = []
    for level in levels:
        model = asdict(source.model(level))
        for optional_bath_field in ("collapse_operators", "coherence_groups"):
            if not model[optional_bath_field]:
                model.pop(optional_bath_field)
        if not include_identity:
            model.pop("identity")
        models.append(model)
    batch_record = asdict(batch)
    for track, record in zip(batch.tracks, batch_record["tracks"], strict=True):
        reference = track.phase_reference_ns
        record["phase_reference_ns"] = [reference.numerator, reference.denominator]
        timing = track.exact_timing
        if timing is None:
            del record["exact_timing"]
        else:
            frequency = timing.time_base.ticks_per_us
            record["exact_timing"]["time_base"] = [
                frequency.numerator,
                frequency.denominator,
            ]
    physics: dict[str, object] = {
        "batch": batch_record,
        "initial_density": source.initial_density,
        "models": models,
        "expansion": asdict(source.flux_expansion())
        if batch.flux_waveform is not None
        else None,
        "slow_envelope_segments_per_period": source.slow_envelope_segments_per_period,
    }
    if not include_identity:
        _omit_zero_phase_references(physics)
    return physics


def _complex_object(value: dict[str, Any]) -> object:
    if value.keys() == {"real", "imag"} and all(
        type(part) in (int, float) for part in value.values()
    ):
        return complex(value["real"], value["imag"])
    return value


def _collapse_operators(model: dict[str, Any]) -> tuple[NDArray[np.complex128], ...]:
    """Decode or validate an optional canonical list of full L matrices."""
    if "collapse_operators" not in model:
        return ()
    field = model["collapse_operators"]
    if not isinstance(field, (list, tuple)) or not field:
        raise ValueError("collapse_operators must be omitted or a nonempty list")
    size = len(model["energies_ghz"])
    jumps = []
    for matrix in field:
        entries = np.asarray(matrix, dtype=object)
        values = [
            _complex_object(item) if isinstance(item, dict) else item
            for item in entries.flat
        ]
        if entries.shape != (size, size) or any(
            type(item) not in (int, float, complex) for item in values
        ):
            raise ValueError(
                f"collapse_operators must contain numeric ({size}, {size}) matrices"
            )
        jump = np.asarray(values, dtype=np.complex128).reshape(size, size)
        if not np.isfinite(jump).all():
            raise ValueError("collapse_operators must be finite")
        jumps.append(jump)
    return tuple(jumps)


def _frozen_coherence_line(line: object) -> object:
    if not isinstance(line, (tuple, list)) or len(line) != 3:
        return line
    target, source, amplitude = line
    if isinstance(amplitude, dict):
        amplitude = _complex_object(amplitude)
    return target, source, amplitude


def _frozen_coherence_groups(model: dict[str, Any]) -> tuple[CoherenceGroup, ...]:
    if "coherence_groups" not in model:
        return ()
    field = model["coherence_groups"]
    if not isinstance(field, (tuple, list)) or not field:
        raise ValueError("coherence_groups must be omitted or a nonempty list")
    groups = tuple(
        tuple(_frozen_coherence_line(line) for line in group)
        if isinstance(group, (tuple, list))
        else group
        for group in field
    )
    rates = np.asarray(model["rates_per_ns"], dtype=np.float64)
    size = len(model["energies_ghz"])
    if rates.shape != (size, size) or not np.isfinite(rates).all():
        raise ValueError(
            "coherence_groups require a finite square directional rate matrix"
        )
    return validate_coherence_groups(groups, rates)


def _frozen_model_rows(value: dict[str, object]) -> dict[FluxLevel, dict[str, Any]]:
    models = value["models"]
    if not isinstance(models, (list, tuple)):
        raise ValueError("frozen models must be a list")
    rows = {}
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("frozen model must be an object")
        level = tuple(model["level"])
        if level in rows:
            raise ValueError(f"duplicate frozen flux level: {level}")
        rows[level] = model
    return rows


def _validate_frozen_models(value: dict[str, object]) -> None:
    for model in _frozen_model_rows(value).values():
        _collapse_operators(model)
        _frozen_coherence_groups(model)


def _integer_ratio(value: object, field: str) -> Fraction:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or type(value[0]) is not int
        or type(value[1]) is not int
        or value[1] <= 0
    ):
        raise ValueError(f"{field} must be a reduced integer ratio")
    ratio = Fraction(value[0], value[1])
    if (ratio.numerator, ratio.denominator) != tuple(value):
        raise ValueError(f"{field} must be a reduced integer ratio")
    return ratio


def _phase_reference_ns(value: object) -> Fraction:
    reference = _integer_ratio(value, "phase_reference_ns")
    try:
        float(reference)
    except OverflowError as error:
        raise ValueError("phase_reference_ns is outside the float64 range") from error
    return reference


def _drive_timing(value: object) -> DriveTiming:
    if not isinstance(value, dict) or value.keys() != {
        "time_base",
        "start_ticks",
        "duration_ticks",
        "sample_period_ticks",
    }:
        raise ValueError(
            "exact_timing requires a time base, tick vectors and sample periods"
        )
    ratio = _integer_ratio(value["time_base"], "exact_timing.time_base")
    periods = value["sample_period_ticks"]
    if not isinstance(periods, (tuple, list)) or any(
        period is not None and type(period) is not int for period in periods
    ):
        raise ValueError(
            "exact_timing.sample_period_ticks must be a sequence of integers or nulls"
        )
    arrays = []
    for field in ("start_ticks", "duration_ticks"):
        vector = value[field]
        if isinstance(vector, np.ndarray) and vector.dtype == np.dtype(np.int64):
            arrays.append(vector)
        elif isinstance(vector, (tuple, list)) and all(
            type(tick) is int for tick in vector
        ):
            try:
                arrays.append(np.asarray(vector, dtype=np.int64))
            except OverflowError as error:
                raise ValueError(
                    f"exact_timing.{field} is outside the int64 range"
                ) from error
        else:
            raise ValueError(f"exact_timing.{field} must be an integer vector")
    try:
        return DriveTiming(TimeBase(ratio), arrays[0], arrays[1], tuple(periods))
    except OverflowError as error:
        raise ValueError("exact_timing exceeds the clock range") from error


def _track(value: dict[str, Any]) -> DriveTrack:
    envelopes = tuple(
        EnvelopeSpec(
            e["kind"], np.asarray(e["samples"], complex), np.asarray(e["sample_ns"])
        )
        for e in value["envelopes"]
    )
    return DriveTrack(
        value["port"],
        np.asarray(value["start_ns"]),
        np.asarray(value["duration_ns"]),
        np.asarray(value["frequency_ghz"]),
        np.asarray(value["phase_rad"]),
        np.asarray(value["amplitude"]),
        envelopes,
        np.asarray(value["envelope_index"]),
        np.asarray(value["active"]),
        phase_reference_ns=_phase_reference_ns(value["phase_reference_ns"]),
        exact_timing=_drive_timing(value["exact_timing"])
        if "exact_timing" in value
        else None,
    )


def _batch(value: dict[str, Any], loops: int, size: int) -> TimelineBatch:
    flux = value["flux"]
    waveform = value["flux_waveform"]
    # Empty JSON lists lose dtype and trailing dimensions; DC model levels
    # retain the loop count even when the batch has no scheduled segments.
    # The source density retains M for empty continuation densities (0,M,M).
    points = np.asarray(
        value["points"], dtype=np.int64 if value["points"] == [] else None
    )
    levels = (
        np.empty((0, loops), dtype=np.int64)
        if value["points"] == [] and flux["level"] == []
        else np.asarray(flux["level"])
    )
    return TimelineBatch(
        points,
        tuple(_track(track) for track in value["tracks"]),
        FluxSchedule(
            np.asarray(flux["offsets"]),
            np.asarray(flux["start_ns"]),
            levels,
        ),
        np.asarray(value["end_ns"]),
        None
        if waveform is None
        else FluxWaveform(
            np.asarray(waveform["offsets"]),
            np.asarray(waveform["time_ns"]),
            np.empty((0, loops), dtype=np.float64)
            if value["points"] == [] and waveform["flux"] == []
            else np.asarray(waveform["flux"]),
        ),
        tuple(tuple(times) for times in value["segment_boundaries"]),
        tuple(
            tuple(SegmentShift(**shift) for shift in shifts)
            for shifts in value["segment_shifts"]
        ),
        None if value["start_ns"] is None else np.asarray(value["start_ns"]),
        None
        if value["initial_densities"] is None
        else np.empty((0, size, size), dtype=np.complex128)
        if value["points"] == [] and value["initial_densities"] == []
        else np.asarray(value["initial_densities"], complex),
    )


def _model(value: dict[str, Any]) -> SecularModel:
    return SecularModel(
        tuple(value["level"]),
        value["identity"],
        np.asarray(value["energies_ghz"]),
        np.asarray(value["eigenvectors"], complex),
        tuple(
            SecularDrive(
                d["name"],
                np.asarray(d["in_phase_ghz"], complex),
                np.asarray(d["quadrature_ghz"], complex),
            )
            for d in value["drives"]
        ),
        np.asarray(value["rates_per_ns"]),
        np.asarray(value["dephasing_per_ns"]),
        collapse_operators=_collapse_operators(value),
        coherence_groups=_frozen_coherence_groups(value),
    )


def read_physical_input(value: dict[str, object]) -> FrozenInput:
    """Reconstruct a physical_input snapshot, including JSON-decoded snapshots.

    Numeric record constructors reject invalid shape, ordering and physics.
    Duplicate flux levels, invalid jumps, coherence groups or phase references
    raise ValueError.
    Missing fields raise KeyError; malformed JSON values raise TypeError or
    ValueError. Identity-free snapshots cannot reconstruct a source. No model
    is built outside the finite supplied mapping and no solver is invoked.
    """
    decoded = json.loads(canonical_json(value), object_hook=_complex_object)
    models = {level: _model(row) for level, row in _frozen_model_rows(decoded).items()}
    expansion = decoded["expansion"]
    restored_expansion = (
        None
        if expansion is None
        else FluxExpansion(
            np.asarray(expansion["static"], complex),
            tuple(
                FluxTerm(t["loop"], t["kind"], np.asarray(t["matrix"], complex))
                for t in expansion["terms"]
            ),
        )
    )
    return FrozenInput(
        ModelSource(
            np.asarray(decoded["initial_density"], complex),
            models.__getitem__,
            restored_expansion,
            slow_envelope_segments_per_period=decoded[
                "slow_envelope_segments_per_period"
            ],
        ),
        _batch(
            decoded["batch"],
            len(decoded["models"][0]["level"]),
            len(decoded["initial_density"]),
        ),
    )


def _unique_names(records: tuple[FrozenRecord, ...]) -> None:
    # JSON callers can supply invalid runtime values despite the record hint.
    names: list[object] = [record.name for record in records]
    if any(not isinstance(name, str) for name in names):
        raise TypeError("frozen manifest names must be strings")
    if len(set(names)) != len(names):
        raise ValueError("duplicate frozen manifest name")


def write_frozen_manifest(
    path: Path,
    records: Iterable[FrozenRecord],
    *,
    metadata: dict[str, object] | None = None,
) -> None:
    """Write records with FROZEN_PHYSICAL_VERSION inside canonical stdlib gzip.

    Calculate both physical hashes. Reject duplicate/non-string names, duplicate
    flux levels, invalid explicit jumps or invalid coherence groups. Omit
    collapse_operators and coherence_groups when absent. Otherwise supply a
    nonempty ordered list of finite jump matrices or of coherence groups in
    the SecularModel layout, respectively.
    Preserve opaque record and optional JSON-encodable manifest metadata. gzip
    has mtime=0 and no filename, so identical inputs produce identical bytes
    regardless of path. Create parents and replace the destination. Serialization
    and I/O errors propagate. No model or solver runs.
    """
    records = tuple(records)
    _unique_names(records)
    for record in records:
        _validate_frozen_models(record.physical)
    payload: dict[str, object] = {
        "version": FROZEN_PHYSICAL_VERSION,
        "inputs": [
            {
                "name": record.name,
                "physical": record.physical,
                "physical_sha256": record.physical_sha256,
                "oracle_sha256": record.oracle_sha256,
                "metadata": record.metadata,
            }
            for record in records
        ],
    }
    if metadata is not None:
        payload["metadata"] = metadata
    data = (canonical_json(payload) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, mtime=0))


def read_frozen_manifest(path: Path) -> tuple[FrozenRecord, ...]:
    """Read a gzip manifest, preserving order and opaque JSON metadata.

    Check FROZEN_PHYSICAL_VERSION, unique names and both physical hashes before
    returning numeric records. Top-level manifest metadata is not returned.
    Bad versions or hashes, duplicate names or flux levels, invalid explicit
    jumps or invalid coherence groups raise ValueError. Optional bath fields
    follow the same rules as in write_frozen_manifest. Missing fields, invalid
    JSON/gzip and I/O errors propagate. Reconstruct a caller-owned source
    separately with read_physical_input(record.physical).
    """
    payload = json.loads(gzip.decompress(path.read_bytes()))
    if payload["version"] != FROZEN_PHYSICAL_VERSION:
        raise ValueError("unsupported frozen manifest version")
    records = tuple(
        FrozenRecord(record["name"], record["physical"], record["metadata"])
        for record in payload["inputs"]
    )
    _unique_names(records)
    for record, stored in zip(records, payload["inputs"], strict=True):
        if record.physical_sha256 != stored["physical_sha256"]:
            raise ValueError(f"frozen manifest physical hash mismatch: {record.name}")
        if record.oracle_sha256 != stored["oracle_sha256"]:
            raise ValueError(f"frozen manifest oracle hash mismatch: {record.name}")
        _validate_frozen_models(record.physical)
    return records


def write_frozen_input(path: Path, source: ModelSource, batch: TimelineBatch) -> None:
    """Write a FROZEN_PHYSICAL_VERSION input and its physical hash to path.

    Parent directories are created and an existing file is replaced. Serialization
    and I/O errors propagate. No solver or Engine work runs.
    """
    physical = physical_input(source, batch)
    _validate_frozen_models(physical)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        canonical_json(
            {
                "version": FROZEN_PHYSICAL_VERSION,
                "physical_sha256": digest(physical),
                "physical": physical,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def read_frozen_input(path: Path) -> FrozenInput:
    """Read a standalone input, checking FROZEN_PHYSICAL_VERSION and content hash.

    Raise ValueError for unknown versions or altered content. Missing/malformed
    files and invalid numeric records fail without building a model or evolving.
    The returned source is caller-owned and must be closed.
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["version"] != FROZEN_PHYSICAL_VERSION:
        raise ValueError("unsupported frozen input version")
    if digest(record["physical"]) != record["physical_sha256"]:
        raise ValueError("frozen input physical hash mismatch")
    return read_physical_input(record["physical"])
