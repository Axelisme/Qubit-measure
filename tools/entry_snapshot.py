"""Capture and compare offline experiment Forms."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Never

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

if TYPE_CHECKING:
    from zcu_tools.core.complex_codec import ComplexTag
    from zcu_tools.gui.app.measure import Registry
    from zcu_tools.gui.app.measure.controller import Controller
    from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
    from zcu_tools.gui.form import FormErrors, FormFieldDescription, FormPath

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOGGER = logging.getLogger(__name__)


class _SelectionError(ValueError):
    pass


def _select(names: list[str], selectors: list[str]) -> list[str]:
    if not selectors:
        return sorted(names)
    selected: set[str] = set()
    seen: set[str] = set()
    for selector in selectors:
        if selector in seen:
            raise _SelectionError(f"duplicate selector: {selector!r}")
        seen.add(selector)
        matches = (
            [selector]
            if selector in names
            else [name for name in names if name.partition("/")[0] == selector]
        )
        if not matches:
            raise _SelectionError(f"unknown adapter key or family: {selector!r}")
        selected.update(matches)
    return sorted(selected)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=_REPO_ROOT, text=True).strip()


def _path_text(path: FormPath) -> str:
    text = ""
    for part in path:
        if isinstance(part, int):
            text += f"[{part}]"
        elif part.isidentifier():
            text += f".{part}" if text else part
        else:
            text += f"[{json.dumps(part, ensure_ascii=False)}]"
    return text or "<root>"


def _encode_complex(value: object) -> ComplexTag:
    from zcu_tools.core.complex_codec import encode_complex

    if not isinstance(value, complex):
        raise TypeError(f"unsupported snapshot value: {type(value).__name__}")
    return encode_complex(value)


def _write(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            default=_encode_complex,
        )
        + "\n",
        encoding="utf-8",
    )


def _descriptions(
    form: TabFormResource, path: FormPath = ()
) -> Iterator[FormFieldDescription]:
    for field in form.describe(path).children:
        yield field
        if field.can_expand:
            yield from _descriptions(form, field.path)


def _field_tree(descriptions: Sequence[FormFieldDescription]) -> dict[str, object]:
    fields = {_path_text(field.path): asdict(field) for field in descriptions}
    return {"fields": fields, "field_order": list(fields)}


def _inline_observations(
    form: TabFormResource, descriptions: Sequence[FormFieldDescription]
) -> dict[str, dict[str, object]]:
    observations = {}
    for field in descriptions:
        if not isinstance(field.branch, dict) or field.branch.get("kind") != "ref":
            continue
        path = _path_text(field.path)
        try:
            form.run_command(field.path, "to_inline")
        except Exception as exc:
            _LOGGER.error("Could not convert %s to inline", path, exc_info=True)
            observations[path] = {
                "inline_error": {"type": type(exc).__name__, "message": str(exc)}
            }
            continue
        children = tuple(_descriptions(form, field.path))
        observations[path] = _field_tree(children)
        observations.update(_inline_observations(form, children))
    return observations


def _errors(errors: FormErrors | None) -> dict[str, str]:
    if errors is None:
        return {}
    return {_path_text(path): message for path, message in errors.messages.items()}


def _observe(ctrl: Controller, name: str) -> dict[str, object]:
    from zcu_tools.gui.form import FormErrors

    try:
        tab = ctrl.tab_control.new_tab(name)
    except Exception as exc:
        # A Form factory can fail without publishing a tab. Keep the rest of the
        # registry observable, but let fixture, read and output failures abort.
        _LOGGER.error("Could not open %s", name, exc_info=True)
        return {"open_error": {"type": type(exc).__name__, "message": str(exc)}}
    try:
        form = ctrl.cfg_resources.lookup(tab)
        descriptions = tuple(_descriptions(form))
        preview = form.preview()
        cfg = form.result()
        record = {
            **_field_tree(descriptions),
            "preview": {
                "values": {
                    _path_text(path): value for path, value in preview.values.items()
                },
                "errors": _errors(preview.errors),
            },
            "result": (
                {"errors": _errors(cfg)}
                if isinstance(cfg, FormErrors)
                else {"cfg": cfg.model_dump(mode="json")}
            ),
        }
        record["inline"] = _inline_observations(form, descriptions)
        return record
    finally:
        ctrl.tab_control.close_tab(tab)


def _capture(
    output: Path,
    selectors: list[str],
    registry_factory: Callable[[], Registry] | None,
    data_dir: Path | None,
) -> None:
    from tools._entry_fixture import (
        DATA_DIR,
        headless_application,
        open_controller,
        register_lab,
        use_fixture_point,
    )
    from tools._experiment_wall_time_inputs import Sources, read_manifest

    factory = register_lab if registry_factory is None else registry_factory
    registry = factory()
    selected = _select(registry.list_names(), selectors)
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=normal"))
    output.mkdir(parents=True)
    sources = Sources(DATA_DIR if data_dir is None else data_dir)
    manifest = read_manifest(sources.manifest.read_bytes())
    _app = headless_application()
    retained: list[ExitStack] = []
    with TemporaryDirectory(prefix="entry-snapshot-") as temp, ExitStack() as cleanup:
        ctrl = open_controller(
            registry, sources, Path(temp) / "project", cleanup, retained
        )
        use_fixture_point(ctrl, manifest.entry, manifest.point)
        adapters = {}
        for index, name in enumerate(selected, start=1):
            filename = f"{index:04d}.json"
            _write(output / filename, _observe(ctrl, name))
            adapters[name] = filename
    _write(
        output / "summary.json",
        {"commit": commit, "dirty": dirty, "adapters": adapters},
    )


class _SnapshotData(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _Summary(_SnapshotData):
    commit: str
    dirty: bool
    adapters: dict[str, str]


class _Preview(_SnapshotData):
    values: dict[str, JsonValue]
    errors: dict[str, str]


class _Cfg(_SnapshotData):
    cfg: dict[str, JsonValue]


class _Errors(_SnapshotData):
    errors: dict[str, str]


class _FieldTree(_SnapshotData):
    fields: dict[str, dict[str, JsonValue]]
    field_order: list[str]


class _ObservationError(_SnapshotData):
    type: str
    message: str


class _FailedInline(_SnapshotData):
    inline_error: _ObservationError


class _OpenForm(_FieldTree):
    preview: _Preview
    result: _Cfg | _Errors
    inline: dict[str, _FieldTree | _FailedInline]


class _FailedForm(_SnapshotData):
    open_error: _ObservationError


type _Record = _OpenForm | _FailedForm

_SUMMARY = TypeAdapter(_Summary)
_RECORD = TypeAdapter(_Record)


def _reject_constant(raw: str) -> Never:
    raise ValueError(f"invalid JSON number: {raw}")


def _finite_float(raw: str) -> float:
    result = float(raw)
    if not math.isfinite(result):
        _reject_constant(raw)
    return result


def _read[T](path: Path, schema: TypeAdapter[T]) -> T:
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
        return schema.validate_python(raw)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _read_records(directory: Path) -> dict[str, _Record]:
    summary_path = directory / "summary.json"
    summary = _read(summary_path, _SUMMARY)
    filenames = list(summary.adapters.values())
    if len(filenames) != len(set(filenames)):
        raise ValueError(f"{summary_path}: shared record filename")
    records = {}
    for name, filename in sorted(summary.adapters.items()):
        if not re.fullmatch(r"[0-9]{4,}\.json", filename):
            raise ValueError(f"{summary_path}: invalid record filename {filename!r}")
        path = directory / filename
        record = _read(path, _RECORD)
        if isinstance(record, _OpenForm):
            for tree in (record, *record.inline.values()):
                if isinstance(tree, _FieldTree) and sorted(tree.fields) != sorted(
                    tree.field_order
                ):
                    raise ValueError(
                        f"{path}: field_order must contain every field path once"
                    )
        records[name] = record
    # Commit and dirty state explain provenance, not Form behaviour.
    return records


def _shown(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _changes(
    before: Mapping[str, JsonValue], after: Mapping[str, JsonValue]
) -> Iterator[tuple[str, str]]:
    for key in sorted(before.keys() | after.keys()):
        old = _shown(before[key]) if key in before else "<missing>"
        new = _shown(after[key]) if key in after else "<missing>"
        if old != new:
            yield key, f"{old} -> {new}"


def _field_changes(name: str, before: _FieldTree, after: _FieldTree) -> Iterator[str]:
    common = before.fields.keys() & after.fields.keys()
    for path in sorted(before.fields.keys() | after.fields.keys()):
        if path not in after.fields:
            yield f"{name} {path}: field removed"
        elif path not in before.fields:
            yield f"{name} {path}: field added"
        else:
            for attr, diff in _changes(before.fields[path], after.fields[path]):
                yield f"{name} {path} {attr}: {diff}"

    # Ignore position shifts caused only by added or removed fields.
    old_order = {
        path: index
        for index, path in enumerate(p for p in before.field_order if p in common)
    }
    new_order = {
        path: index
        for index, path in enumerate(p for p in after.field_order if p in common)
    }
    for path, diff in _changes(old_order, new_order):
        yield f"{name} {path} field position: {diff}"


def _leaves(value: JsonValue, path: FormPath = ()) -> Iterator[tuple[str, JsonValue]]:
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _leaves(item, (*path, key))
    elif isinstance(value, list) and value:
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, index))
    else:
        yield _path_text(path), value


def _cfg_leaves(result: _Cfg | _Errors) -> dict[str, JsonValue]:
    return dict(_leaves(result.cfg)) if isinstance(result, _Cfg) else {}


def _form_errors(result: _Cfg | _Errors) -> dict[str, str]:
    return result.errors if isinstance(result, _Errors) else {}


def _open_status(record: _Record) -> str:
    if isinstance(record, _FailedForm):
        error = record.open_error
        return f"{error.type}: {_shown(error.message)}"
    return "opened"


def _inline_status(observation: _FieldTree | _FailedInline | None) -> str:
    if isinstance(observation, _FailedInline):
        error = observation.inline_error
        return f"{error.type}: {_shown(error.message)}"
    return "not referenced" if observation is None else "expanded"


def _inline_changes(name: str, before: _OpenForm, after: _OpenForm) -> Iterator[str]:
    empty = _FieldTree(fields={}, field_order=[])
    for path in sorted(before.inline.keys() | after.inline.keys()):
        old, new = before.inline.get(path), after.inline.get(path)
        if isinstance(old, _FailedInline) or isinstance(new, _FailedInline):
            old_status, new_status = _inline_status(old), _inline_status(new)
            if old_status != new_status:
                yield f"{name} {path} inline error: {old_status} -> {new_status}"
        else:
            yield from _field_changes(name, old or empty, new or empty)


def _record_changes(name: str, before: _Record, after: _Record) -> Iterator[str]:
    if isinstance(before, _FailedForm) or isinstance(after, _FailedForm):
        old, new = _open_status(before), _open_status(after)
        if old != new:
            yield f"{name} <root> open error: {old} -> {new}"
        return

    yield from _field_changes(name, before, after)
    yield from _inline_changes(name, before, after)
    for label, old_values, new_values in (
        ("preview", before.preview.values, after.preview.values),
        ("preview error", before.preview.errors, after.preview.errors),
        ("result error", _form_errors(before.result), _form_errors(after.result)),
        ("cfg", _cfg_leaves(before.result), _cfg_leaves(after.result)),
    ):
        for path, diff in _changes(old_values, new_values):
            yield f"{name} {path} {label}: {diff}"


def _compare(before: Path, after: Path) -> int:
    old, new = _read_records(before), _read_records(after)
    lines = []
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            lines.append(f"{name}: adapter removed")
        elif name not in old:
            lines.append(f"{name}: adapter added")
        else:
            lines.extend(_record_changes(name, old[name], new[name]))
    if not lines:
        return 0
    print("\n".join(lines))
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser(
        "capture", help="record adapter Forms without running them"
    )
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--select", action="extend", nargs="+", metavar="NAME")
    compare = commands.add_parser(
        "compare", help="show Form differences between two captures"
    )
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    registry_factory: Callable[[], Registry] | None = None,
    data_dir: Path | None = None,
) -> int:
    """Run the snapshot CLI; None argv reads sys.argv.

    registry_factory supplies registered adapters for capture in place of the
    default lab assembly. data_dir overrides the board, FTF settings, manifest
    and fixture project for an injected environment. Capture returns 0 for completed output, 1 for a tool
    or environment error and 2 for misuse. Compare returns 0 for identical
    Forms, 1 for differences and 2 for misuse or a snapshot read/format error.
    """
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    if args.command == "compare":
        try:
            return _compare(args.before, args.after)
        except (OSError, ValueError) as exc:
            print(f"entry snapshot: {exc}", file=sys.stderr)
            return 2
    try:
        _capture(args.output, args.select or [], registry_factory, data_dir)
    except _SelectionError as exc:
        print(f"entry snapshot: {exc}", file=sys.stderr)
        return 2
    except Exception:
        _LOGGER.exception("Could not capture entry snapshot")
        return 1
    return 0


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
