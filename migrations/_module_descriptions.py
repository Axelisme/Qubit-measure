"""Offline-only move from a module's former description field to metadata."""

from pydantic import TypeAdapter

# Only these fields held inline modules at the cutover. Do not descend into
# arbitrary YAML mappings, waveforms, or user-authored metadata.
_INLINE_MODULES = {
    "reset/pulse": ("pulse_cfg",),
    "reset/two_pulse": ("pulse1_cfg", "pulse2_cfg"),
    "reset/bath": ("cavity_tone_cfg", "qubit_tone_cfg", "pi2_cfg"),
    "reset/herald": ("readout", "prepare"),
    "reset/mux_herald": ("readout", "prepare"),
    "gate/cz": ("pulse_qubit1", "pulse_qubit2"),
}
_MAPPING = TypeAdapter(dict[object, object])


class DescriptionConflict(ValueError):
    """A legacy description cannot be moved without altering existing metadata."""


def move_module_descriptions(
    module: dict[object, object], path: str, *, changes: list[str] | None = None
) -> None:
    """Move descriptions within a disposable module candidate.

    Report each move as text in changes if supplied. Raise ValueError with
    the field path if existing metadata cannot accept the move. The caller
    discards the whole candidate on failure. Referenced modules stay strings.
    """
    if "desc" in module:
        metadata = module.get("metadata", {})
        if not isinstance(metadata, dict):
            raise DescriptionConflict(f"{path}: conflict: expected a metadata mapping")
        if "desc" in metadata:
            raise DescriptionConflict(f"{path}: conflict: metadata.desc already exists")
        value = module.pop("desc")
        module["metadata"] = {**metadata, "desc": value}
        if changes is not None:
            changes.append(f"{path}: desc: {value!r} -> metadata.desc: {value!r}")
    family = module.get("type")
    if not isinstance(family, str):
        return
    for name in _INLINE_MODULES.get(family, ()):
        child = module.get(name)
        if isinstance(child, dict):
            candidate = _MAPPING.validate_python(child, strict=True)
            move_module_descriptions(candidate, f"{path}.{name}", changes=changes)
            module[name] = candidate
