"""Command options and run provenance for the family Pareto tool."""

import argparse
import os
import platform
import subprocess
from importlib.metadata import version
from math import isfinite
from pathlib import Path

from tools.family_pareto_results import ACCURACY_LIMIT, DIRECTLY_RETAINED, InputResult
from tools.family_pareto_storage import local_data_directory


def tested_state() -> dict[str, str | bool]:
    """Read Git HEAD/tree/dirty facts through the external Git process boundary."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    return {
        "head": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "dirty": bool(git("status", "--porcelain")),
        "cwd": str(Path.cwd()),
    }


def scenario_paths(args: argparse.Namespace, run_id: str) -> None:
    """Fill default paths for an explicitly selected scenario."""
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


DEFAULT_EVOLVE_TIMEOUT = 300.0


def _timeout_seconds(text: str) -> float:
    seconds = float(text)
    if not isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected finite positive seconds")
    return seconds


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
                "are equally accurate; neither policy is default/fixed or "
                f"directly retained ({', '.join(sorted(DIRECTLY_RETAINED))}); "
                "per shared measured mode and wall/CPU metric, "
                "competitor_time < .9 * target_time"
            ),
            "unavailable_exception": "NoValidKernel",
        },
    }
