"""Assemble the six-fluxonium demo entry and offline measure-GUI resources."""

import logging
import os
from pathlib import Path
from shlex import quote

from pydantic import TypeAdapter
from zcu_tools.format_version import YamlMap
from zcu_tools.gui.app.measure.startup_context import StartupContext, simulation_workers
from zcu_tools.gui.session.aliases import AliasRow
from zcu_tools.program import load_soccfg
from zcu_tools.resources.entry import DestinationExistsError, load_entry_template
from zcu_tools.simulators.six_fluxonium.environment import six_fluxonium
from zcu_tools.simulators.startup import install_simulation_soc

PROFILE_PATH = Path(__file__).resolve().parent.parent / "profiles" / "qick_216_v2.yaml"


def startup(ctx: StartupContext) -> None:
    """Open six-fluxonium-demo/initial and install mock SoC and seven DC drivers.

    ctx is the GUI's typed startup capability on its background worker, after
    component/adapter registration. New entries use adjacent entry-template.yaml
    and seed point aliases once; existing entries reopen unchanged. Physical
    values come only from adjacent six_fluxonium.yaml. If it is missing,
    raise FileNotFoundError with a template copy command before creating an entry.
    No hardware, acquire or numeric warmup runs during startup. The mock SoC
    evolves each qubit independently on demand, with one fewer worker than host
    CPUs, at least one. Q1_bias..Q6_bias each affect only their own qubit. The shared
    coil_bias affects all six. Both contributions use per-qubit offsets and
    periods in A. No fast-flux line is installed. Single-tone scans use pulse
    gen0/ADC0; mux uses gen7/ADC2..7. Q1..Q6 charge drives use gen1..6.
    All seven non-mux generators are v6; drives need no mixer frequency.

    Successfully registered drivers become GUI-owned. The on-close callback
    closes the backend after acquire drain, then drops borrowed driver references
    before closing any untransferred devices. Backend failure does not skip device
    cleanup; simultaneous cleanup failures are preserved in an ExceptionGroup.
    Partial entries and startup errors propagate; no fallback environment runs.
    """
    settings_path = Path(__file__).resolve().with_name("six_fluxonium.yaml")
    if not settings_path.exists():
        template_path = settings_path.with_name("default.yaml")
        raise FileNotFoundError(
            f"Missing simulation working copy: {settings_path}. Create it with: "
            f"cp {quote(str(template_path))} {quote(str(settings_path))}"
        )

    try:
        ctx.setup.new_entry("six-fluxonium-demo")
    except DestinationExistsError as exists:
        ctx.progress("Reopening six-fluxonium demo entry")
        try:
            ctx.setup.open_entry("six-fluxonium-demo")
        except FileNotFoundError as missing:
            raise RuntimeError(
                f"six-fluxonium-demo is incomplete ({exists.filename} exists, "
                f"{missing.filename} is missing). Restore the missing Result entry "
                "files before retrying, or select a new project root."
            ) from missing
        ctx.setup.use_point("initial")
    else:
        _seed_entry(ctx)

    ctx.progress("Building offline six-fluxonium resources")
    settings_path = settings_path.resolve()
    profile_path = PROFILE_PATH.resolve()
    soccfg = load_soccfg(profile_path)
    environment = six_fluxonium(
        settings_path, workers=simulation_workers(os.cpu_count()), soccfg=soccfg
    )
    transferred: set[str] = set()

    def close_environment() -> None:
        errors: list[Exception] = []
        try:
            environment.close()
        except Exception as error:
            logging.exception("Six-fluxonium backend cleanup failed")
            errors.append(error)
        finally:
            try:
                for name in transferred:
                    environment.devices.drop_device(name)
                environment.devices.close_all_devices()
            except Exception as error:
                logging.exception("Six-fluxonium device cleanup failed")
                errors.append(error)
        if errors:
            raise ExceptionGroup("six-fluxonium resource cleanup failed", errors)

    ctx.on_close(close_environment)
    install_simulation_soc(
        ctx.calls.call,
        lambda: ctx.soc.install(environment.soc, environment.soccfg),
        logger=logging.getLogger("zcu_lab.simulation_envs"),
        source="six_fluxonium",
        model_yaml=settings_path,
        profile_yaml=profile_path,
    )
    for name, driver in environment.devices.get_all_devices().items():
        ctx.devices.register(name, driver)
        transferred.add(name)


def _seed_entry(ctx: StartupContext) -> None:
    template = load_entry_template(Path(__file__).with_name("entry-template.yaml"))
    for name, component in template.components.items():
        fields = TypeAdapter(YamlMap).validate_python(
            component.model_dump(exclude_unset=True)
        )
        fields.pop("kind")
        ctx.context.add_component(name, component.kind, fields, point=None)
    ctx.setup.new_point("initial")
    ctx.context.apply_alias_rows(
        tuple(
            AliasRow(name, value) for name, value in template.aliases.aliases.items()
        ),
        point="initial",
    )
