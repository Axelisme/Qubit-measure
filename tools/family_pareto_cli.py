"""Command options and scenario paths for the family Pareto tool."""

import argparse
import os
import platform
from importlib.metadata import version
from math import isfinite
from pathlib import Path

from tools.family_pareto_results import ACCURACY_LIMIT, DIRECTLY_RETAINED, InputResult
from tools.family_pareto_storage import local_data_directory


def scenario_paths(args: argparse.Namespace, run_id: str) -> None:
    """Fill missing paths in parsed args in place; explicit paths take priority.

    Every selection defaults to the shared benchmark references directory. For
    the default library or a named scenario, missing output (or missing report
    or journal during measurement) gets a new shared directory for this run_id.
    An explicit index without a scenario still requires explicit output paths;
    leave an invalid invocation for the caller to reject before any Git lookup.
    Only a named scenario gets a summary.json beside output and a tracked
    scenario JSON for comparison. Git and filesystem errors propagate, including
    an existing run directory when creating one.
    """
    explicit_batch = args.scenario is None and args.index is not None
    missing_complete_paths = args.output is None or (
        not args.check_references and args.summary is None
    )
    if explicit_batch and missing_complete_paths:
        return
    needs_run_directory = not explicit_batch and (
        missing_complete_paths
        or (not args.check_references and args.partial_output is None)
    )
    if args.reference_cache is None or needs_run_directory:
        data = local_data_directory()
        if args.reference_cache is None:
            args.reference_cache = data / "references"
        if needs_run_directory:
            directory = data / (args.scenario or "library") / run_id
            directory.mkdir(parents=True)
            args.output = args.output or directory / "matrix.json"
            args.summary = args.summary or directory / "report.md"
            args.partial_output = args.partial_output or directory / "journal.jsonl"
    if args.scenario is None or args.output is None:
        return
    args.summary_output = args.summary_output or args.output.with_name("summary.json")
    args.compare_summary = args.compare_summary or (
        Path(__file__).parent
        / "data"
        / "family_pareto"
        / "summaries"
        / f"{args.scenario}.json"
    )


DEFAULT_EVOLVE_TIMEOUT = 300.0


def _timeout_seconds(text: str) -> float:
    seconds = float(text)
    if not isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected finite positive seconds")
    return seconds


def parse_command(argv: list[str] | None) -> argparse.Namespace:
    """Parse CLI arguments excluding the program name; None uses process args.

    The namespace has Path values for supplied paths, None for omitted paths
    and names, and False for omitted switches. The evolve timeout is a positive
    finite float with a default of 300 seconds. This does not select scenes, apply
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
    parser.add_argument(
        "--evolve-timeout",
        type=_timeout_seconds,
        default=DEFAULT_EVOLVE_TIMEOUT,
        metavar="SECONDS",
        help="wall-clock budget for each evolve, including warmups (default: %(default)g s)",
    )
    return parser.parse_args(argv)


def execution_metadata(
    reference_cache: Path | None, evolve_timeout: float, rows: list[InputResult]
) -> dict[str, object]:
    """Return matrix provenance for the measured rows and CLI configuration.

    reference_cache supplies the cache-only reference path, if configured.
    evolve_timeout is the per-evolve wall budget in seconds. The caller owns
    file writes. Missing installed distribution versions raise PackageNotFoundError.
    """
    return {
        "libraries": {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("zcu-tools", "numpy", "scipy", "numba", "pydantic")
            },
        },
        "native_thread_settings": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },
        "measurement": {
            "entry": "routing.evolve",
            "evolve_timeout_seconds": evolve_timeout,
            "telemetry": True,
            "dominance_cpu_source": "process_time around complete routing.evolve",
            "family_cpu_source": "FamilyRouting prepare_cpu_s/apply_cpu_s, calling-thread CPU",
            "budget": 1e-3,
            "workers": 1,
            "maximum_samples_per_mode": 5,
            "slow_first_evolve_wall_seconds": 60,
            "slow_clear_history": "unmeasured; n=0; no median or dominance",
            "slow_retain_history": "same session immediately after first evolve; n=1",
            "reference_cache_only": True,
            "reference_cache": str(reference_cache) if reference_cache else None,
            "reference_total_wall_seconds": sum(
                row.oracle_wall_seconds for row in rows
            ),
            "reference_total_cpu_seconds": sum(row.oracle_cpu_seconds for row in rows),
            "warmups_per_warm_mode": 2,
            "oracle_coarse": [2e-10, 2e-12],
            "oracle_fine": [2e-12, 2e-14],
            "oracle_convergence_limit": 2e-6,
            "accuracy_limit": ACCURACY_LIMIT,
            "dominance": (
                "both policies' maximum complete-sequence final density errors "
                f"<= accuracy_limit ({ACCURACY_LIMIT:g}); qualified policies "
                "are equally accurate; neither family is directly retained "
                f"({', '.join(sorted(DIRECTLY_RETAINED))}); "
                "per shared measured mode and wall/CPU metric, "
                "competitor_time < .9 * target_time"
            ),
            "unavailable_exception": "NoValidKernel",
        },
    }
