"""Convert one component's params.json, T1 result and workflow samples in an entry."""

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from zcu_tools.resources.analysis_source import AnalysisSource
from zcu_tools.resources.dispersive_file import (
    DispersiveFile,
    DispersiveParams,
    save_dispersive_file,
)
from zcu_tools.resources.entry.storage import bind_record_table
from zcu_tools.resources.predictor_file import (
    PredictorFile,
    PredictorFlux,
    PredictorSource,
    save_predictor_file,
    validate_predictor_file,
)
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams
from zcu_tools.utils import atomic_replace

from migrations.backup import keep_copy
from migrations.entry_layout import OLD_FOLDERS

type JsonRow = dict[str, JsonValue]

# Sections of params.json that name the qubit and hold no analysis result.
_IDENTITY = {"project", "name", "schema_version"}
# Workflow row member -> column prefix of a single Run's sample.
_LIFETIMES = {"t1": "t1", "t2ramsey": "t2r", "t2echo": "t2e"}


@dataclass(frozen=True)
class Outcome:
    """What happened to one file or params.json section.

    item names the source and path the file it belongs in. converted: written.
    convertible: a preview succeeded. skipped: already in the current format.
    kept: not converted and still only in the source. failed: could not be
    converted. detail explains the last three and may add a warning.
    """

    item: str
    path: Path
    status: Literal["converted", "convertible", "skipped", "kept", "failed"]
    detail: str = ""


class _Section(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)
    timestamp: JsonValue = None


class _Energies(_Section):
    EJ: float
    EC: float
    EL: float


class _FluxdepFit(_Section):
    params: _Energies
    flux_half: float
    flux_period: float


class _Dispersive(_Section):
    g: float
    bare_rf: float


class _T1Fit(_Section):
    params: dict[Literal["Q_cap", "x_qp", "Q_ind", "Temp"], float]
    stderr: dict[str, float | None] | None = None
    fixed: list[str] = []


def _source(section: _Section) -> AnalysisSource:
    """Keep the recorded time if it has a time zone; otherwise it is unknown."""
    value = section.timestamp
    try:
        return AnalysisSource.model_validate({"run_id": None, "created_at": value})
    except ValidationError:
        return AnalysisSource(run_id=None, created_at=None)


def _predictor(raw: JsonValue, device: tuple[str, str] | None) -> PredictorFile:
    fit = _FluxdepFit.model_validate(raw)
    if device is None:
        raise ValueError("params.json names no instrument; pass --device NAME=UNIT")
    if fit.flux_period == 0:
        raise ValueError("flux_period must be nonzero")
    name, unit = device
    source = _source(fit)
    document = PredictorFile(
        "fluxonium",
        FluxoniumParams(fit.params.EJ, fit.params.EC, fit.params.EL),
        PredictorFlux(
            0.5 - fit.flux_half / fit.flux_period, {name: fit.flux_period}, {name: unit}
        ),
        PredictorSource(source.run_id, source.created_at),
    )
    validate_predictor_file(document)
    return document


def _dispersive(raw: JsonValue) -> DispersiveFile:
    fit = _Dispersive.model_validate(raw)
    return DispersiveFile(
        format="zcu.dispersive",
        version=1,
        params=DispersiveParams(g=fit.g, bare_rf=fit.bare_rf),
        source=_source(fit),
    )


def _t1_text(raw: JsonValue) -> str:
    """Return a zcu.t1-curve v2 document with the fitted values unchanged."""
    fit = _T1Fit.model_validate(raw)
    if "Temp" not in fit.params or len(fit.params) < 2:
        raise ValueError("params needs Temp and at least one mechanism")
    stderr = fit.stderr or {}
    document = {
        "format": "zcu.t1-curve",
        "version": 2,
        "params": fit.params,
        "stderr": {name: stderr.get(name) for name in fit.params},
        "fixed": fit.fixed,
    }
    return json.dumps(document, indent=2)


_T1_WARNING = (
    "values unchanged; quality factors fitted before ADR-0071 may be off by 2π"
)


def convert_entry(
    entry: Path,
    component: str,
    *,
    params: Path | None = None,
    device: tuple[str, str] | None = None,
    backup: Path | None = None,
) -> list[Outcome]:
    """Convert the old analysis files of one component of a result entry.

    params is an old params.json: its fluxdep, dispersive and T1 sections become
    predictors/, dispersive/ and t1_curve/<component>.json under analysis/, unless
    that file exists. device is the (instrument name, unit) of its flux values,
    which params.json does not record. In the entry, a version 1 T1 result becomes version 2
    and old workflow samples get the columns of a single Run.

    Without backup nothing is written. With backup, each replaced file is first
    copied there under its path relative to entry. params is never changed.
    Every item converts independently and reports its own Outcome. Raise
    ValueError for a backup inside entry, a missing entry directory, a component
    that is not a single path component, and an entry in the old layout, whose
    newer results would be missed.
    Close programs that write to the entry first.
    """
    if not entry.is_dir():
        raise ValueError(f"{entry} is not a directory")
    if backup is not None and backup.resolve().is_relative_to(entry.resolve()):
        raise ValueError("the backup directory must be outside the entry")
    if old := [folder for folder in OLD_FOLDERS if (entry / folder).exists()]:
        raise ValueError(
            f"{entry} still has {', '.join(old)}; run migrations.entry_layout first"
        )
    bind_record_table(entry, component)  # refuses names that lead elsewhere
    outcomes: list[Outcome] = []
    if params is not None:
        outcomes += _convert_params(
            entry, component, params, device, write=backup is not None
        )
    for item, name, convert, detail in (
        ("T1 result", f"analysis/t1_curve/{component}.json", _upgrade_t1, _T1_WARNING),
        ("samples", f"samples/{component}.jsonl", _upgrade_samples, ""),
    ):
        if (entry / name).exists():
            kept = backup / name if backup is not None else None
            outcomes.append(_replace(item, entry / name, convert, kept, detail))
    return outcomes


def _convert_params(
    entry: Path,
    component: str,
    params: Path,
    device: tuple[str, str] | None,
    *,
    write: bool,
) -> list[Outcome]:
    try:
        sections = TypeAdapter(JsonRow).validate_json(params.read_bytes())
    except (OSError, ValueError) as error:
        return [Outcome("params.json", params, "failed", str(error))]

    def predictor(raw: JsonValue) -> Callable[[Path], None]:
        document = _predictor(raw, device)
        return lambda path: save_predictor_file(path, document)

    def dispersive(raw: JsonValue) -> Callable[[Path], None]:
        document = _dispersive(raw)
        return lambda path: save_dispersive_file(path, document)

    def t1_curve(raw: JsonValue) -> Callable[[Path], None]:
        text = _t1_text(raw)
        return lambda path: _write(path, text.encode())

    outcomes: list[Outcome] = []
    for name, folder, prepare, detail in (
        ("fluxdep_fit", "predictors", predictor, ""),
        ("dispersive", "dispersive", dispersive, ""),
        ("t1_curve_fit", "t1_curve", t1_curve, _T1_WARNING),
    ):
        path = entry / "analysis" / folder / f"{component}.json"
        if name not in sections:
            continue
        if path.exists():
            outcomes.append(Outcome(name, path, "skipped", "the file already exists"))
            continue
        try:
            save = prepare(sections[name])
            if write:
                path.parent.mkdir(parents=True, exist_ok=True)
                save(path)
        except (OSError, ValueError) as error:
            # One bad section must not stop the others; params.json is unchanged.
            outcomes.append(Outcome(name, path, "failed", str(error)))
        else:
            status = "converted" if write else "convertible"
            outcomes.append(Outcome(name, path, status, detail))
    return outcomes + _unconverted(sections, params)


def _unconverted(sections: JsonRow, params: Path) -> list[Outcome]:
    """List content of params.json that has no place in the new files."""
    known = _IDENTITY | {"fluxdep_fit", "dispersive", "t1_curve_fit"}
    left = {name: value for name, value in sections.items() if name not in known}
    fit = sections.get("fluxdep_fit")
    if isinstance(fit, dict) and fit.get("plot_transitions"):
        left["fluxdep_fit.plot_transitions"] = fit["plot_transitions"]
    return [
        Outcome(name, params, "kept", json.dumps(value, ensure_ascii=False))
        for name, value in left.items()
    ]


def _upgrade_t1(content: bytes) -> bytes | None:
    document = TypeAdapter(JsonRow).validate_json(content)
    if document.get("format") != "zcu.t1-curve":
        raise ValueError("not a zcu.t1-curve file")
    if document.get("version") == 2:
        return None
    if document.get("version") != 1:
        raise ValueError(f"unknown version {document.get('version')!r}")
    return _t1_text(document.get("params")).encode()


def _upgrade_samples(content: bytes) -> bytes | None:
    lines: list[bytes] = []
    changed = False
    for number, line in enumerate(content.splitlines(keepends=True), start=1):
        try:
            if not line.endswith(b"\n"):
                raise ValueError("incomplete tail: expected LF")
            row = TypeAdapter(JsonRow).validate_json(line)
            converted = _flat_row(row)
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from error
        if converted != row:
            changed = True
            line = (json.dumps(converted, ensure_ascii=False) + "\n").encode()
        lines.append(line)
    return b"".join(lines) if changed else None


def _flat_row(row: JsonRow) -> JsonRow:
    """Move the values of an old workflow row to columns; return others as they are."""
    if not str(row.get("source")).startswith("workflow:"):
        return row
    result = dict(row)
    columns: JsonRow = {}
    for member, column in _LIFETIMES.items():
        nested = row.get(member)
        if isinstance(nested, dict) and "us" in nested:
            rest = dict(nested)
            columns[f"{column}_us"] = rest.pop("us")
            columns[f"{column}_err_us"] = rest.pop("err_us", None)
            result[member] = rest
    frequency = row.get("frequency")
    if isinstance(frequency, dict) and "freq_mhz" in frequency:
        rest = dict(frequency)
        columns["freq_mhz"] = rest.pop("freq_mhz")
        columns["freq_err_mhz"] = rest.pop("err_mhz", None)
        result["frequency"] = rest
    if isinstance(row.get("flux"), dict):
        # The commanded instrument value, not a flux in Phi0.
        columns["flux_setpoint"] = result.pop("flux")
    if taken := sorted(columns.keys() & result.keys()):
        raise ValueError(f"both the old and the new form of {', '.join(taken)}")
    return {**result, **columns}


def _replace(
    item: str,
    path: Path,
    convert: Callable[[bytes], bytes | None],
    kept: Path | None,
    detail: str,
) -> Outcome:
    try:
        converted = convert(path.read_bytes())
        if converted is None:
            return Outcome(item, path, "skipped", "already in the current format")
        if kept is None:
            return Outcome(item, path, "convertible", detail)
        keep_copy(path, kept)
        _write(path, converted)
    except (OSError, ValueError) as error:
        # One unreadable file must not stop the others; it is unchanged.
        return Outcome(item, path, "failed", str(error))
    return Outcome(item, path, "converted", detail)


def _write(path: Path, content: bytes) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        atomic_replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _device(text: str) -> tuple[str, str]:
    name, separator, unit = text.partition("=")
    if not (name and separator and unit):
        raise argparse.ArgumentTypeError("expected NAME=UNIT, for example bias=A")
    return name, unit


def main(argv: Sequence[str] | None = None) -> int:
    """Preview or convert one component; return 1 if any item failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path, help="result entry directory")
    parser.add_argument("--component", required=True, help="component name, e.g. Q4")
    parser.add_argument("--params", type=Path, help="old params.json of this qubit")
    parser.add_argument(
        "--device",
        type=_device,
        metavar="NAME=UNIT",
        help="instrument that set the flux in params.json, and its unit",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        help="write the files, after copying each replaced one under this directory",
    )
    options = parser.parse_args(argv)
    outcomes = convert_entry(
        options.entry,
        options.component,
        params=options.params,
        device=options.device,
        backup=options.backup,
    )
    for outcome in outcomes:
        print(f"{outcome.status}: {outcome.item} ({outcome.path})")
        if outcome.detail:
            print(f"  {outcome.detail}")
    return int(any(outcome.status == "failed" for outcome in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
