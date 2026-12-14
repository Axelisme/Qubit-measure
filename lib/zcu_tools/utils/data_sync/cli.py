"""Manage the LabData roots and transfer them with rclone."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from zcu_tools.utils import atomic_replace

from . import rclone, setup
from .binding import bind_checkout
from .discovery import list_sources
from .settings import (
    STATE_DIR,
    TRANSFER_FILTERS,
    SyncSettings,
    load_default_prefix,
    load_settings,
    local_scope,
    physical_labdata,
    save_default_prefix,
    save_settings,
    validate_prefix,
)


def _parser() -> argparse.ArgumentParser:
    config_dir, cache_dir = rclone.user_directories()
    parser = argparse.ArgumentParser(
        prog="sync_data.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Transfers use the saved checkout prefix unless you specify a different\n"
            "prefix or use --all to transfer both entire roots.\n"
            "For copy and sync, push goes local → cloud; pull goes cloud → local.\n"
            "All transfers show rclone's live progress, including dry runs.\n"
            "Use --dry-run to preview or --interactive for native prompts. Without\n"
            "--interactive, the tool does not ask before transferring or deleting.\n"
            "sync and regular bisync default to --track-renames. The wrapper does not\n"
            "add it for copy or resync. Set RCLONE_TRACK_RENAMES=false to disable it.\n\n"
            "For a new bisync path pair, preview with bisync --resync --dry-run.\n"
            "Check the preview before resyncing. Path1 (local) wins differing files\n"
            "by default on resync; rclone determines content and time comparisons,\n"
            "conflicts and deletion propagation. See COMMAND --help for details."
        ),
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=config_dir,
        help="Per-user rclone account directory (rclone.conf), shared by checkouts",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=cache_dir,
        help="Verified rclone download cache and native bisync history",
    )
    actions = parser.add_subparsers(dest="action", required=True, metavar="COMMAND")
    configure = actions.add_parser(
        "setup",
        help="Set the transfer roots and optionally link the checkout to a prefix",
        description=(
            "Press Enter to keep saved roots, or type 'change' to choose new ones in rclone's Web GUI. "
            "The GUI also opens for first setup or when saved settings cannot be reused. "
            "Setting a prefix creates or verifies the checkout links before saving it. "
            "With reusable roots, --prefix does not open the GUI."
        ),
    )
    configure.add_argument(
        "--prefix",
        help="Relative subdirectory for checkout links and default transfers",
    )
    configure.add_argument(
        "--labdata",
        help="Reconfigure with this existing local LabData root, relative to the working directory",
    )
    configure.add_argument(
        "--no-browser",
        action="store_true",
        help="Print a private setup link instead of opening it",
    )
    link = actions.add_parser(
        "link",
        help="Link the checkout and save its prefix for default transfers",
        description=(
            "Link checkout result/ and Database/ to the given LabData subdirectory, "
            "then save it as the default transfer prefix. Do not overwrite existing data or conflicting links."
        ),
    )
    link.add_argument(
        "prefix", help="Relative subdirectory under the configured local LabData root"
    )
    status = actions.add_parser(
        "status",
        help="Report the saved transfer roots and prefix",
        description=(
            "Read the saved roots and prefix without inspecting checkout links or contacting the cloud. "
            "Exit 0 when roots and account config are saved, even if no prefix is set."
        ),
    )
    status.add_argument(
        "--json", action="store_true", help="Emit machine-readable status"
    )
    actions.add_parser(
        "sources",
        help="List cloud project prefixes for opening in the GUI",
        description="List cloud subdirectories containing result/ or Database/ for opening in the GUI. Does not select transfer scopes.",
    )
    copy = actions.add_parser(
        "copy",
        help="Copy in one direction without deleting destination-only files",
        description="Run rclone copy in one direction. Copy does not delete destination-only files.",
    )
    _add_direction(copy)
    _add_transfer_options(copy)
    sync = actions.add_parser(
        "sync",
        help="Mirror in one direction, deleting destination-only files",
        description=(
            "Run rclone sync in one direction. Sync deletes destination-only files "
            "to mirror the source; use copy to keep them. "
            "Uses --track-renames by default to move matched files without retransferring them "
            "when the backend supports it. Set RCLONE_TRACK_RENAMES=false to disable it."
        ),
    )
    _add_direction(sync)
    _add_transfer_options(sync)
    bisync = actions.add_parser(
        "bisync",
        help="Synchronize in both directions using native bisync history",
        description=(
            "Run rclone bisync with local LabData as Path1 and the cloud as Path2. "
            "Each path pair needs its own initialization: first preview with "
            "bisync --resync --dry-run using the intended scope, then "
            "rerun without --dry-run after checking the preview. Later runs use "
            "the saved native history without --resync. "
            "rclone handles conflicts and deletion propagation. "
            "Uses --track-renames by default to move matched files without retransferring them "
            "when the backend supports it. The wrapper does not add it with --resync or --resync-mode. "
            "Set RCLONE_TRACK_RENAMES=false to disable it. Renames still count toward "
            "the default 50% --max-delete limit; split large batches. In a dry run, "
            "look for the Renamed: summary even if the plan says Queue delete or Queue copy."
        ),
    )
    _add_transfer_options(bisync)
    bisync.add_argument(
        "--resync",
        action="store_true",
        help="Initialize or rebuild native history, preferring local Path1 for differing files by default",
    )
    bisync.add_argument(
        "--resync-mode",
        choices=("path1", "path2", "newer", "older", "larger", "smaller"),
        help="Resync and choose which version to keep when files differ (Path1: local; Path2: cloud)",
    )
    return parser


def _add_direction(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "direction",
        choices=("push", "pull"),
        help="push: local → cloud; pull: cloud → local",
    )


def _add_transfer_options(parser: argparse.ArgumentParser) -> None:
    parser.epilog = (
        "Uses rclone --fast-list by default. Set RCLONE_FAST_LIST=false to disable it."
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "prefix",
        nargs="?",
        help="Relative subdirectory on both sides (default: the saved checkout prefix)",
    )
    scope.add_argument(
        "--all",
        dest="all_roots",
        action="store_true",
        help="Transfer both entire roots instead of selecting a prefix",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview native changes without transferring or deleting files",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Ask before changes using rclone's prompts; otherwise no confirmation",
    )


def _transfer_prefix(args: argparse.Namespace, settings_dir: Path) -> str | None:
    if args.all_roots:
        return None
    if args.prefix is not None:
        return args.prefix
    prefix = load_default_prefix(settings_dir)
    if prefix is None:
        raise ValueError(
            "No default transfer prefix. Run 'sync_data.py link PREFIX', "
            "pass a prefix to this command, or use --all for both entire roots."
        )
    return prefix


def _transfer(
    args: argparse.Namespace,
    checkout: Path,
    selection: SyncSettings,
    config_dir: Path,
    cache_dir: Path,
) -> int:
    prefix = _transfer_prefix(args, checkout / STATE_DIR)
    local = str(local_scope(checkout, selection.labdata, prefix))
    remote = selection.remote_path(prefix)
    runtime_cache = cache_dir / STATE_DIR / "runtime"
    options = [
        "--cache-dir",
        str(runtime_cache),
        "--copy-links=false",
        "--links=false",
        "--local-links=false",
        "--delete-excluded=false",
        "--ignore-case",
        "--progress",
    ]
    if "RCLONE_FAST_LIST" not in os.environ:
        options.append("--fast-list")
    source, target = local, remote
    track_renames = args.action == "sync"
    if args.action == "bisync":
        track_renames = not args.resync and args.resync_mode is None
        options += _prepare_bisync_options(
            args, runtime_cache / "bisync", local, remote
        )
    else:
        if args.direction == "pull":
            source, target = remote, local
        for rule in TRANSFER_FILTERS:
            options += ["--filter", rule]
    if track_renames and "RCLONE_TRACK_RENAMES" not in os.environ:
        options.append("--track-renames")
    if args.dry_run:
        options.append("--dry-run")
    if args.interactive:
        options.append("--interactive")
    binary = rclone.prepare_rclone(cache_dir)
    arrow = "<->" if args.action == "bisync" else "->"
    print(f"{args.action}: {source} {arrow} {target}", flush=True)
    return rclone.run_cli(
        binary,
        config_dir,
        [args.action, source, target, *options],
        interactive=args.interactive,
    ).returncode


def _prepare_bisync_options(
    args: argparse.Namespace, workdir: Path, local: str, remote: str
) -> list[str]:
    # rclone stores the filter checksum beside the filter file. Give each pair
    # its own stable file so resyncing one pair cannot revalidate another's rules.
    pair_id = hashlib.sha256(f"{local}\0{remote}".encode("utf-8")).hexdigest()
    filters_dir = workdir / "filters"
    filters_dir.mkdir(parents=True, exist_ok=True)
    # Grep for the fixed bisync-filters- prefix to find these cached files.
    filters = filters_dir / f"bisync-filters-{pair_id}.rules"
    with tempfile.TemporaryDirectory(dir=filters_dir) as staging:
        staged = Path(staging) / "filters.rules"
        staged.write_text(
            "\n".join(TRANSFER_FILTERS) + "\n", encoding="utf-8", newline="\n"
        )
        atomic_replace(staged, filters)
    options = ["--workdir", str(workdir), "--filters-file", str(filters)]
    if args.resync:
        options.append("--resync")
    if args.resync_mode is not None:
        options += ["--resync-mode", args.resync_mode]
    return options


def _print_roots(selection: SyncSettings) -> None:
    print(f"LabData: {selection.labdata}")
    print(f"Cloud root: {selection.remote_root}")


def _status(
    selection: SyncSettings | None, checkout: Path, *, has_account: bool, as_json: bool
) -> int:
    prefix = load_default_prefix(checkout / STATE_DIR)
    configured = selection is not None and has_account
    if as_json:
        print(
            json.dumps(
                {
                    "configured": configured,
                    "remote_root": selection.remote_root if selection else None,
                    "prefix": prefix,
                    "labdata": str(selection.labdata) if selection else None,
                    "project_root": str(checkout),
                },
                ensure_ascii=False,
            )
        )
    else:
        if selection is not None:
            _print_roots(selection)
        if not configured:
            print("Not configured. Run 'sync_data.py setup' first.")
        print(f"Prefix: {prefix or '(not set)'}")
    return 0 if configured else 1


def _run_setup(
    checkout: Path, config_dir: Path, cache_dir: Path, args: argparse.Namespace
) -> int:
    settings_dir = checkout / STATE_DIR
    prefix = validate_prefix(args.prefix) if args.prefix is not None else None
    labdata = Path(args.labdata).expanduser() if args.labdata is not None else None
    if labdata is not None:
        physical_labdata(checkout, labdata)
    selection = (
        _reuse_saved_roots(checkout, settings_dir, confirm=prefix is None)
        if labdata is None and (config_dir / "rclone.conf").is_file()
        else None
    )
    new_roots = selection is None
    if selection is None:
        config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        remote_root = setup.select_remote_root(
            rclone.prepare_rclone(cache_dir),
            config_dir,
            cache_dir,
            no_browser=args.no_browser,
        )
        selection = _confirm_settings(checkout, remote_root, labdata)
    if prefix is None:
        current = load_default_prefix(settings_dir)
        prefix = _prompt_prefix(current)
        if prefix is None and new_roots:
            prefix = current

    if not new_roots and prefix is None:
        print("Kept saved transfer settings.")
        return 0
    _save_checkout_settings(checkout, selection, prefix=prefix, save_roots=new_roots)
    return 0


def _save_checkout_settings(
    checkout: Path, selection: SyncSettings, *, prefix: str | None, save_roots: bool
) -> None:
    if prefix is not None:
        bind_checkout(checkout, local_scope(checkout, selection.labdata, prefix))

    settings_dir = checkout / STATE_DIR
    if save_roots:
        settings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        save_settings(settings_dir, selection)
        print("Saved transfer roots.")
    if prefix is not None:
        save_default_prefix(settings_dir, prefix)
        print(f"Linked checkout and saved prefix: {prefix}")


def _reuse_saved_roots(
    checkout: Path, settings_dir: Path, *, confirm: bool
) -> SyncSettings | None:
    try:
        saved = load_settings(settings_dir)
        if saved is None:
            return None
        local_scope(checkout, saved.labdata, None)
    except ValueError as exc:
        print(f"Cannot reuse saved roots: {exc}", file=sys.stderr)
        return None

    if not confirm:
        return saved
    _print_roots(saved)
    try:
        while True:
            choice = input("Press Enter to keep these roots, or type 'change': ")
            match choice.strip().lower():
                case "":
                    return saved
                case "change":
                    return None
                case _:
                    print("Press Enter or type 'change' (Ctrl+C cancels).")
    except EOFError as exc:
        raise RuntimeError("Setup cancelled: no settings were saved.") from exc


def _prompt_prefix(current: str | None) -> str | None:
    hint = f"Enter to keep {current}" if current is not None else "Enter to skip"
    try:
        prefix = input(f"Checkout and transfer prefix [{hint}]: ")
    except EOFError as exc:
        raise RuntimeError("Setup cancelled: no settings were saved.") from exc
    return validate_prefix(prefix) if prefix else None


def _prompt_labdata(default: Path) -> Path:
    prompt = f"Existing local LabData root [{default}]: "
    while True:
        try:
            path = input(prompt)
        except UnicodeDecodeError as exc:
            message = f"Local LabData path input is not valid {exc.encoding}."
            # Buffered input may have consumed more than just the failed line.
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                raise ValueError(message) from exc
            print(f"{message} Retype the path.", file=sys.stderr)
        else:
            return Path(path or default).expanduser()


def _confirm_settings(
    checkout: Path, remote_root: str, labdata: Path | None
) -> SyncSettings:
    try:
        if labdata is None:
            remote, _, folder = remote_root.partition(":")
            default = Path.home() / (folder.rsplit("/", 1)[-1] or remote)
            labdata = _prompt_labdata(default)
        # The filesystem may have changed while the remote picker was open.
        selection = SyncSettings(remote_root, physical_labdata(checkout, labdata))
        _print_roots(selection)
        input("Verify these roots, then press Enter to continue (Ctrl+C cancels): ")
    except EOFError as exc:
        raise RuntimeError("Setup cancelled: no settings were saved.") from exc
    return selection


def _run(args: argparse.Namespace, checkout: Path) -> int:
    config_dir = args.config_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    if args.action == "setup":
        return _run_setup(checkout, config_dir, cache_dir, args)
    selection = load_settings(checkout / STATE_DIR)
    account = config_dir / "rclone.conf"
    if args.action == "status":
        return _status(
            selection, checkout, has_account=account.is_file(), as_json=args.json
        )
    if selection is None or (args.action != "link" and not account.is_file()):
        print("Not configured. Run 'sync_data.py setup' first.", file=sys.stderr)
        return 2
    if args.action == "link":
        _save_checkout_settings(
            checkout, selection, prefix=args.prefix, save_roots=False
        )
        return 0
    if args.action == "sources":
        for source in list_sources(
            rclone.prepare_rclone(cache_dir), config_dir, selection.remote_root
        ):
            print(source)
        return 0
    return _transfer(args, checkout, selection, config_dir, cache_dir)


def main(argv: list[str] | None = None, *, checkout: Path) -> int:
    """Run argv (None reads sys.argv) using checkout for settings and links.

    Setup can select new roots in the rclone Web GUI. Setting a prefix
    through setup or link binds checkout data directories before saving it.
    Transfers select the saved prefix, an override, or both roots with --all.
    Return rclone's status after a transfer, or nonzero on a local error.
    Argparse raises SystemExit for help or invalid syntax.
    """
    # ADR-0072: The script supplies the checkout; this module does not locate it.
    parser = _parser()
    try:
        return _run(parser.parse_args(argv), checkout.resolve())
    except KeyboardInterrupt:
        print("\nData sync cancelled.", file=sys.stderr)
        return 130
    except subprocess.CalledProcessError as exc:
        print(
            f"Could not list cloud sources (rclone exit {exc.returncode}).",
            file=sys.stderr,
        )
        return exc.returncode
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Data sync failed: {exc}", file=sys.stderr)
        return 1
