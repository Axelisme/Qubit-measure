"""Default measure session policy, independent of the framework's layout cache.

The framework owns this script; user startup scripts live under zcu_lab and
may import and call startup(ctx) from here.

Only this script owns measure-session.json under ctx.cache_root. Aliases remain
point-local in points/<label>/aliases.yaml and return when that point is selected.
Authored tab inputs are copied as opaque Form JSON.
No hardware settings, raw measurement data or component bindings are saved here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict

from zcu_tools.gui.app.measure.services.tab_input import TabInput
from zcu_tools.gui.app.measure.startup_context import StartupContext

logger = logging.getLogger(__name__)


class _Soc(BaseModel):
    address: str
    port: int


class _Device(BaseModel):
    name: str
    type_name: str
    address: str


class _Tab(BaseModel):
    adapter: str
    input: str


class _Session(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    soc: _Soc | None = None
    devices: tuple[_Device, ...] = ()
    entry: str | None = None
    point: str | None = None
    tabs: tuple[_Tab, ...] = ()


def _save(ctx: StartupContext, path: Path, restore: _Restore) -> None:
    # on_close runs on-owner after drain, before managed drivers/SoC are removed.
    current_soc = ctx.soc.current()
    soc = (
        _Soc(address=current_soc.ip, port=current_soc.port)
        if current_soc is not None
        else restore.failed_soc
    )
    selection = ctx.setup.current()
    entry = selection.entry.name if selection.entry is not None else None
    point = selection.point_label
    tabs = tuple(
        _Tab(adapter=tab.adapter_name, input=tab.input.form_json)
        for tab in ctx.tabs.current()
    )
    failed = restore.failed_selection
    if failed is not None and (entry, point) == (restore.entry_after_failure, None):
        # Nothing was selected since the failure, so the next startup retries it.
        entry, point = failed.entry, failed.point
        tabs = (*failed.tabs, *tabs)
    snapshot = _Session(
        soc=soc,
        devices=tuple(
            _Device(name=row.name, type_name=row.type_name, address=row.address)
            for row in ctx.devices.current()
        ),
        entry=entry,
        point=point,
        tabs=tabs,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(snapshot.model_dump_json(indent=2))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _Restore:
    """Isolate the script's restore attempts and keep what _save must not lose.

    failed_soc is the saved endpoint this startup could not connect.
    failed_selection is the saved session whose entry or point could not be
    selected; its tabs were skipped. entry_after_failure is the entry that was
    left open then, with no point: None when the entry itself failed.
    """

    def __init__(self, ctx: StartupContext) -> None:
        self.ctx = ctx
        self.restored = 0
        self.failed = 0
        self.skipped = 0
        self.reset = 0
        self.failed_soc: _Soc | None = None
        self.failed_selection: _Session | None = None
        self.entry_after_failure: str | None = None

    def attempt(self, label: str, action: Callable[[], object]) -> bool:
        self.ctx.progress(f"Restoring {label}")
        try:
            action()
        except Exception:
            # This script, not the framework, owns per-item failure isolation.
            self.failed += 1
            logger.exception("Startup could not restore %s", label)
            return False
        self.restored += 1
        return True

    def tab(self, saved: _Tab) -> None:
        tab_id = self.ctx.tabs.new_tab(saved.adapter, input=TabInput(saved.input))
        if self.ctx.tabs.dropped_input_paths(tab_id):
            self.reset += 1

    def finish(self) -> None:
        message = f"Startup: {self.restored} restored, {self.failed} failed, {self.skipped} skipped"
        if self.reset:
            message += f"; tabs with fields reset to defaults: {self.reset} (see log)"
        self.ctx.summary(message)


def _restore_devices(ctx: StartupContext, saved: _Session, restore: _Restore) -> None:
    for device in saved.devices:
        connected = restore.attempt(
            f"device {device.name}",
            partial(ctx.devices.connect, device.name, device.type_name, device.address),
        )
        if not connected:
            try:
                ctx.devices.remember(device.name, device.type_name, device.address)
            except Exception:
                restore.failed += 1
                logger.exception("Startup could not remember device %s", device.name)


def _restore_tabs(ctx: StartupContext, saved: _Session, restore: _Restore) -> None:
    entry = saved.entry
    point = saved.point
    entry_ready = entry is not None and restore.attempt(
        f"entry {entry}", partial(ctx.setup.open_entry, entry)
    )
    selection_ready = entry_ready and (
        point is None
        or restore.attempt(f"point {point}", partial(ctx.setup.use_point, point))
    )
    if not selection_ready:
        if entry is not None:
            restore.failed_selection = saved
            restore.entry_after_failure = entry if entry_ready else None
        restore.skipped += len(saved.tabs)
        if saved.tabs:
            logger.warning(
                "Startup skipped %s tabs: entry/point not ready", len(saved.tabs)
            )
        return
    for tab in saved.tabs:
        restore.attempt(f"tab {tab.adapter}", partial(restore.tab, tab))


def startup(ctx: StartupContext) -> None:
    """Restore the script's own cache in order, then save live state on normal close.

    Called by the trusted script runner on a worker. SoC and each device failure
    is logged without dialogs; failed devices remain remembered for Reconnect.
    Tabs open after this run opens the saved entry and, when non-null, its point.
    A null point uses Global. A failed explicit point never falls back to Global.
    No later source selection retries skipped tabs. On-close saves the then-live
    state. A SoC endpoint that failed here stays saved while no endpoint is
    connected; an entry or point that failed stays saved with its skipped tabs
    until another one is selected. A tab that failed on its own is not kept.
    Tabs without a Form are not saved. Force kill cannot guarantee a save.
    """
    path = ctx.cache_root / "measure-session.json"
    restore = _Restore(ctx)
    ctx.on_close(lambda: _save(ctx, path, restore))
    try:
        saved = _Session.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        restore.finish()
        return
    except (OSError, ValueError):
        restore.failed += 1
        logger.exception("Startup could not read session cache %s", path)
        restore.finish()
        return
    soc = saved.soc
    if soc is not None and not restore.attempt(
        "SoC", partial(ctx.soc.connect, soc.address, soc.port)
    ):
        restore.failed_soc = soc
    _restore_devices(ctx, saved, restore)
    _restore_tabs(ctx, saved, restore)
    restore.finish()
