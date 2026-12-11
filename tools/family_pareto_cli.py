"""Command options and scenario paths for the family Pareto tool."""

import argparse
from pathlib import Path

from tools.family_pareto_storage import local_data_directory


def scenario_paths(args: argparse.Namespace, run_id: str) -> None:
    """Fill missing paths in parsed args in place; do nothing without a scenario.

    The reference cache defaults to the shared benchmark references directory.
    If output is missing, or measurement lacks a report or journal path, create
    the shared benchmark directory for this scenario and run_id. Use it for
    any missing matrix, report and journal paths. The scenario summary defaults
    to summary.json beside output and compares against the tracked scenario JSON.
    Git lookup and directory creation errors propagate, including an existing
    scenario/run_id directory when creating one.
    """
    if args.scenario is None:
        return
    if args.reference_cache is None:
        args.reference_cache = local_data_directory() / "references"
    if args.output is None or (
        not args.check_references
        and (args.summary is None or args.partial_output is None)
    ):
        directory = local_data_directory() / args.scenario / run_id
        directory.mkdir(parents=True)
        args.output = args.output or directory / "matrix.json"
        args.summary = args.summary or directory / "report.md"
        args.partial_output = args.partial_output or directory / "journal.jsonl"
    args.summary_output = args.summary_output or args.output.with_name("summary.json")
    args.compare_summary = args.compare_summary or (
        Path(__file__).parent
        / "data"
        / "family_pareto"
        / "summaries"
        / f"{args.scenario}.json"
    )


def parse_command(argv: list[str] | None) -> argparse.Namespace:
    """Parse CLI arguments excluding the program name; None uses process args.

    The namespace has Path values for supplied paths, None for omitted value
    options, and False for omitted switches. This does not select scenes, apply
    scenario path defaults or touch output paths. argparse raises SystemExit for
    help (0) or invalid syntax (2).
    """
    parser = argparse.ArgumentParser(
        description="Measure routing.evolve families, not program.acquire latency."
    )
    parser.add_argument("--scenario")
    parser.add_argument(
        "--exclusive",
        action="store_true",
        help="annotation only; does not acquire a lock",
    )
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--check-references", action="store_true")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--scene-cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--compare-summary", type=Path)
    parser.add_argument("--partial-output", type=Path)
    parser.add_argument("--families", metavar="NAME[,NAME...]")
    return parser.parse_args(argv)
