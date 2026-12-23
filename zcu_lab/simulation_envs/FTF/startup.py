"""Open or create the FTF entry and install offline resources in a measure GUI."""

import logging
import os
from pathlib import Path
from shlex import quote

from pydantic import TypeAdapter
from zcu_tools.format_version import YamlMap
from zcu_tools.gui.app.measure.startup_context import (
    StartupContext,
    StartupParameters,
    StartupSetup,
    simulation_workers,
)
from zcu_tools.gui.session.context_types import LibraryChange
from zcu_tools.program import load_soccfg
from zcu_tools.resources.context.library import ModuleLibrary
from zcu_tools.resources.entry import (
    DestinationExistsError,
    EntryTemplate,
    load_entry_template,
)
from zcu_tools.simulators.ftf.config import load_ftf
from zcu_tools.simulators.ftf.environment import ftf
from zcu_tools.simulators.startup import install_simulation_soc

PROFILE_PATH = Path(__file__).resolve().parents[1] / "profiles" / "qick_216_v2.yaml"


def startup(ctx: StartupContext) -> None:
    """Select ftf-demo/initial, seeding it from the template on first use.

    The template binds qubit1=Q1, qubit2=Q2, coupler=coupler and mux=MG12
    for two-qubit forms. Existing entries keep their aliases; update the point's
    Aliases if the current bindings are missing.
    The template seeds the half-flux components and module slots. The script
    installs the demo library in the entry's global documents before creating
    the point, so `initial` inherits both the components and their modules.

    ctx is the GUI's typed startup capability, called on its background worker
    after lab components/adapters are registered. Use the GUI's data project
    roots, not the shell cwd. An existing ftf-demo is reopened unchanged at its
    initial point, so later edits survive restarts; the template only seeds a
    new entry. No predictor file is created. A missing ftf.yaml raises
    FileNotFoundError with a copy command before entry creation.
    Template, entry, environment and binding failures propagate to
    the startup runner, which retains completed work and registered cleanup.

    Reserve one host CPU, with at least one simulation worker. Start shared
    background compilation of CPU targets and eligible OpenCL programs. This script never acquires
    or controls hardware. The installed SoC and each registered driver become
    GUI-owned (ADR-0064). Registered drivers leave the environment; the GUI
    releases the backend through environment.close when it uninstalls the SoC.
    """
    settings_path = Path(__file__).resolve().with_name("ftf.yaml")
    if not settings_path.exists():
        template_path = settings_path.with_name("default.yaml")
        raise FileNotFoundError(
            f"Missing simulation working copy: {settings_path}. Create it with: "
            f"cp {quote(str(template_path))} {quote(str(settings_path))}"
        )
    settings_path = settings_path.resolve()
    settings = load_ftf(settings_path)
    template = load_entry_template(Path(__file__).with_name("entry-template.yaml"))
    try:
        ctx.setup.new_entry("ftf-demo")
    except DestinationExistsError as exists:
        ctx.progress("Reopening FTF demo entry")
        try:
            ctx.setup.open_entry("ftf-demo")
        except FileNotFoundError as missing:
            # The Result entry could not be reopened. Database is neither
            # checked nor created by entry creation or opening.
            raise RuntimeError(
                f"ftf-demo is incomplete ({exists.filename} exists, "
                f"{missing.filename} is missing). Restore the missing Result entry "
                "files before retrying, or select a new project root."
            ) from missing
        ctx.setup.use_point("initial")
    else:
        ctx.progress("Seeding FTF demo entry from template")
        seed_demo_point(
            ctx.setup,
            ctx.context,
            template,
            Path(__file__).with_name("entry-library.yaml"),
        )

    ctx.progress("Building offline FTF resources")
    profile_path = PROFILE_PATH.resolve()
    soccfg = load_soccfg(profile_path)
    environment = ftf(
        settings,
        workers=simulation_workers(os.cpu_count()),
        soccfg=soccfg,
    )
    environment.start_warmup()
    install_simulation_soc(
        ctx.calls.call,
        lambda: ctx.soc.install(
            environment.soc, environment.soccfg, release=environment.close
        ),
        logger=logging.getLogger("zcu_lab.simulation_envs"),
        source="ftf",
        model_yaml=settings_path,
        profile_yaml=profile_path,
    )
    for name, driver in environment.devices.get_all_devices().items():
        ctx.devices.register(name, driver)
        # The GUI owns this driver now; the environment keeps only what it owns.
        environment.devices.drop_device(name)


def seed_demo_point(
    setup: StartupSetup,
    context: StartupParameters,
    template: EntryTemplate,
    library_path: Path,
    *,
    point: str = "initial",
) -> None:
    """Populate a new open entry and select its demo point without starting FTF.

    Install the authored components and library in global documents, then
    inherit them into point and install its aliases. Use a fresh entry;
    validation and owner failures propagate without rolling back earlier writes.
    """
    library = ModuleLibrary(library_path).snapshot()
    if invalid := library.document().invalid_entries:
        raise ValueError(f"Invalid FTF demo module library: {invalid}")
    for name, component in template.components.items():
        fields = TypeAdapter(YamlMap).validate_python(
            component.model_dump(exclude_unset=True)
        )
        fields.pop("kind")
        context.add_component(name, component.kind, fields, point=None)

    def install_library() -> None:
        control = context.control
        target = control.read_context()
        for key in library.module_keys():
            control.apply_library_change(
                target,
                LibraryChange("module", "put", key, module=library.module_spec(key)),
            )
        for key in library.waveform_keys():
            control.apply_library_change(
                target,
                LibraryChange(
                    "waveform", "put", key, waveform=library.waveform_spec(key)
                ),
            )

    context.calls.call(install_library)
    setup.new_point(point)
    context.apply_aliases(template.aliases.aliases, point=point)
