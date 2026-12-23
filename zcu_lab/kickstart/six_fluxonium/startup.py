"""Create or reopen six-fluxonium; no hardware connection or simulation loading."""

from pathlib import Path

from pydantic import TypeAdapter
from zcu_tools.format_version import YamlMap
from zcu_tools.gui.app.measure.startup_context import StartupContext
from zcu_tools.resources.entry import DestinationExistsError, load_entry_template


def startup(ctx: StartupContext) -> None:
    """Select six-fluxonium/initial, creating template components and aliases on first use.

    ctx is the GUI startup capability, called after lab component registration.
    Use its project roots, not the shell cwd. A new entry gets the adjacent
    entry-template.yaml components in global documents, then an initial point with those
    components and persisted aliases. Existing six-fluxonium/initial is opened unchanged.
    The template seeds Q1-Q6, R1-R6 and MG123456 and leaves channels, frequencies,
    energies and flux_dev blank.
    The template binds mux, qubit and resonator. Scalar forms read the local
    DC device from $qubit.flux_dev, not a separate alias; fill it after connecting
    that device.
    Existing entries keep their aliases; add missing roles in Aliases.
    No SoC or device commands run, no simulation is loaded, and no close
    callback is registered.

    A partial entry raises RuntimeError with recovery instructions. Missing
    initial, template, validation and I/O errors propagate to the startup
    runner; completed operations remain in place without rollback.
    """
    try:
        ctx.setup.new_entry("six-fluxonium")
    except DestinationExistsError as exists:
        ctx.progress("Reopening six-fluxonium entry")
        try:
            ctx.setup.open_entry("six-fluxonium")
        except FileNotFoundError as missing:
            # Never overwrite a partial entry left by an interrupted creation.
            raise RuntimeError(
                f"six-fluxonium is incomplete ({exists.filename} exists, "
                f"{missing.filename} is missing). Restore the missing Result entry "
                "files before retrying, or select a new project root."
            ) from missing
        ctx.setup.use_point("initial")
    else:
        ctx.progress("Seeding six-fluxonium entry from template")
        template = load_entry_template(Path(__file__).with_name("entry-template.yaml"))
        for name, component in template.components.items():
            fields = TypeAdapter(YamlMap).validate_python(
                component.model_dump(exclude_unset=True)
            )
            fields.pop("kind")
            ctx.context.add_component(name, component.kind, fields, point=None)
        ctx.setup.new_point("initial")
        ctx.context.apply_aliases(template.aliases.aliases, point="initial")
