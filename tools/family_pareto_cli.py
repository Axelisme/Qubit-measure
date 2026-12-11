"""Command options and scenario paths for the family Pareto tool."""

import argparse
from pathlib import Path

from tools.family_pareto_results import ALL_FAMILIES
from tools.family_pareto_storage import local_data_directory


def parse_families(names: str | None, *, checking_references: bool) -> tuple[str, ...]:
    """Validate the family selection for this CLI mode."""
    if names is None:
        return ALL_FAMILIES
    if checking_references:
        raise ValueError("--families cannot be combined with --check-references")
    families = tuple(dict.fromkeys(names.split(",")))
    unknown = [name for name in families if name not in ALL_FAMILIES]
    if unknown:
        raise ValueError(
            f"Unknown families: {unknown}. Legal names: {', '.join(ALL_FAMILIES)}"
        )
    return families


def scenario_paths(args: argparse.Namespace, run_id: str) -> tuple[Path, Path] | None:
    """Fill scenario defaults and return the summary output and comparison paths."""
    if args.scenario is None:
        return None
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
    summary_output: Path = args.summary_output or args.output.with_name("summary.json")
    compare_summary: Path = args.compare_summary or (
        Path(__file__).parent
        / "data"
        / "family_pareto"
        / "summaries"
        / f"{args.scenario}.json"
    )
    return summary_output, compare_summary


def parse_command(argv: list[str] | None) -> argparse.Namespace:
    """Parse arguments without loading scenes or creating output paths."""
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
