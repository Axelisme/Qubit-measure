"""Performance benchmark for `zcu_tools.notebook.analysis.fluxdep.fitting`.

Not a pytest test — run manually:

    .venv/bin/python tests/notebook/analysis/fluxdep/bench_fitting.py --quick
    .venv/bin/python tests/notebook/analysis/fluxdep/bench_fitting.py --n-fluxs 128
    .venv/bin/python tests/notebook/analysis/fluxdep/bench_fitting.py \
        --db Database/simulation/fluxonium_1.h5 \
        --out bench_results/baseline.json

Use `--compare <file.json>` to print side-by-side percentage diffs vs a
previously-saved run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from functools import partial
from statistics import median
from typing import Literal, NotRequired, ReadOnly, TypedDict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
_LIB = os.path.join(_REPO_ROOT, "lib")
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# tolerated: Standalone execution needs repo/lib on sys.path for TransitionDict.
from zcu_tools.analysis.fluxdep.models import TransitionDict  # noqa: E402

# tolerated: Standalone execution needs repo/lib on sys.path for search kernels.
from zcu_tools.analysis.fluxdep.search_njit import (  # noqa: E402
    candidate_breakpoint_search,
    entry_lower_bound,
    eval_dist_bounded,
)

# tolerated: Standalone execution needs repo/lib on sys.path for fitting helpers.
from zcu_tools.notebook.analysis.fluxdep.fitting import (  # noqa: E402
    fit_spectrum,
    search_in_database,
)

# tolerated: Standalone execution needs the repo root on sys.path for test helpers.
from tests.notebook.analysis.fluxdep._synthetic import synth_ABC  # noqa: E402


class _TimingStats(TypedDict):
    """Timing record shared by the microbenchmarks.

    median: Median elapsed time across all repeats, in seconds.
    min: Fastest elapsed time across all repeats, in seconds.
    n: Number of repeats.
    """

    median: float
    min: float
    n: int


class _MacroCaseStats(TypedDict):
    """Result shared by the search and spectrum-fit benchmark cases.

    time: Elapsed time for the case, in seconds.
    best: Best EJ, EC, EL parameters, in the database's original units.
    max_rel_err: Maximum dimensionless relative error against true_params.
    """

    time: float
    best: list[float]
    max_rel_err: float


class _MacroReport(TypedDict, total=False):
    """Sparse macrobenchmark report; all fields are absent if the DB is missing.

    true_params: Synthetic observation's reference parameter tuple, in the
        database's original units; present when the DB exists.
    search_njobs1: Search result with one worker; present when the DB exists.
    search_njobsN: Search result with all workers; present when the DB exists.
    fit_spectrum: Spectrum-fit result; absent in quick mode or if the DB is missing.
    """

    true_params: tuple[float, ...]
    search_njobs1: _MacroCaseStats
    search_njobsN: _MacroCaseStats
    fit_spectrum: _MacroCaseStats


class _RunReport(TypedDict):
    """Report produced by run for summary, comparison, and JSON output.

    git_sha: Current revision string, or "unknown" if git lookup fails.
    quick: Original args.quick value, preserved without conversion or validation.
    micro: Case names mapped to elapsed-time statistics in seconds and repeat
        counts; always present.
    macro: Sparse macrobenchmark results, with case times in seconds; absent
        unless args.db is truthy. An unavailable DB produces an empty section.
    """

    git_sha: str
    quick: object
    micro: dict[str, _TimingStats]
    macro: NotRequired[_MacroReport]


class _ComparisonReport(TypedDict, total=False):
    """Shared section projection for a current run and historical JSON baseline.

    micro: Optional mapping from microbenchmark case names to arbitrary payloads;
        timing payloads conventionally contain elapsed seconds.
    macro: Optional mapping from macrobenchmark entry names to arbitrary payloads;
        timing payloads conventionally contain elapsed seconds.

    Neither entry fields nor extra top-level keys are restricted here. ReadOnly
    permits the producer's more specific sections without freezing or copying
    the underlying dictionaries; the comparison reader does not assign them.
    """

    micro: ReadOnly[Mapping[str, object]]
    macro: ReadOnly[Mapping[str, object]]


def _timed(fn, *, repeat=5) -> _TimingStats:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return {"median": median(times), "min": min(times), "n": repeat}


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT
        )
        return out.decode().strip()
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return "unknown"


def warm_up():
    """Trigger JIT compilation so it doesn't skew timing."""
    A, B, C = synth_ABC(N=10, K=4, a_true=1.5)
    eval_dist_bounded(A, 1.5, B, C, 1.0)
    candidate_breakpoint_search(A, B, C, 0.5, 3.0)
    entry_lower_bound(A, B, C, 0.5, 3.0)


def micro_benches(quick: bool) -> dict[str, _TimingStats]:
    shapes = [(240, 6), (240, 12), (240, 40)]
    if quick:
        shapes = [(60, 6)]

    repeat = 3 if quick else 11
    out: dict[str, _TimingStats] = {}

    for N, K in shapes:
        A, B, C = synth_ABC(N=N, K=K, a_true=1.5, seed=1)
        key = f"N{N}_K{K}"
        d_true = eval_dist_bounded(A, 1.5, B, C, 1e9)

        out[f"eval_dist_bounded_loose/{key}"] = _timed(
            partial(eval_dist_bounded, A, 1.5, B, C, 1e9), repeat=repeat
        )
        out[f"eval_dist_bounded_tight/{key}"] = _timed(
            partial(eval_dist_bounded, A, 1.5, B, C, d_true + 1e-9), repeat=repeat
        )
        out[f"candidate_breakpoint_search/{key}"] = _timed(
            partial(candidate_breakpoint_search, A, B, C, 0.5, 3.0), repeat=repeat
        )
        out[f"entry_lower_bound/{key}"] = _timed(
            partial(entry_lower_bound, A, B, C, 0.5, 3.0), repeat=repeat
        )

        # Correctness assert for regressions.
        d_cbs, a_cbs = candidate_breakpoint_search(A, B, C, 0.5, 3.0)
        assert abs(a_cbs - 1.5) < 1e-6, f"cbs regression at {key}: a={a_cbs}"
        assert d_cbs < 1e-8, f"cbs regression at {key}: d={d_cbs}"

    return out


def _synth_observation(db_path: str, idx: int, n_fluxs: int, transitions):
    """Generate a synthetic (fluxs, freqs) observation using one DB entry."""
    import h5py

    with h5py.File(db_path, "r") as f:
        f_fluxs: np.ndarray = np.asarray(f["fluxs"])
        f_params: np.ndarray = np.asarray(f["params"])
        f_energies: np.ndarray = np.asarray(f["energies"])

    fluxs = np.linspace(0.05, 0.95, n_fluxs)
    params = tuple(float(x) for x in f_params[idx])
    # Interp energies at chosen fluxs.
    energies = np.empty((n_fluxs, f_energies.shape[2]))
    for m in range(f_energies.shape[2]):
        energies[:, m] = np.interp(fluxs, f_fluxs, f_energies[idx, :, m])

    from zcu_tools.analysis.fluxdep.models import energy2transition

    fs, _ = energy2transition(energies, transitions)
    # Pick one observed transition per flux (column 0) — clean data.
    freqs = fs[:, 0]
    return fluxs, freqs, params


def macro_benches(
    db_path: str, quick: bool, n_fluxs: int | None = None
) -> _MacroReport:
    if not os.path.exists(db_path):
        print(f"[skip macro] DB not found: {db_path}")
        return {}

    transitions: TransitionDict = {"transitions": [(0, 1), (0, 2), (1, 2)]}
    if n_fluxs is None:
        n_fluxs = 30 if quick else 128
    fluxs, freqs, true_params = _synth_observation(
        db_path, idx=100, n_fluxs=n_fluxs, transitions=transitions
    )

    EJb = (3.0, 15.0)
    ECb = (0.2, 2.0)
    ELb = (0.5, 2.0)

    out: _MacroReport = {"true_params": true_params}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases: list[tuple[Literal["search_njobs1", "search_njobsN"], int]] = [
        ("search_njobs1", 1),
        ("search_njobsN", -1),
    ]

    for name, n_jobs in cases:
        t0 = time.perf_counter()
        best_params, fig = search_in_database(
            fluxs,
            freqs,
            db_path,
            transitions,
            EJb,
            ECb,
            ELb,
            n_jobs=n_jobs,
        )
        dt = time.perf_counter() - t0
        plt.close(fig)
        err = max(
            abs(bp - tp) / tp for bp, tp in zip(best_params, true_params, strict=False)
        )
        out[name] = {"time": dt, "best": list(best_params), "max_rel_err": err}

    # fit_spectrum benchmark.
    if not quick:
        from zcu_tools.analysis.fluxdep.search import SpectrumPoints

        p0, p1, p2 = true_params
        init: tuple[float, float, float] = (p0 * 1.02, p1 * 1.02, p2 * 1.02)
        points = SpectrumPoints(
            fluxs,
            freqs,
            float(fluxs[1] - fluxs[0]),
            (float(freqs.min()) - 0.25, float(freqs.max()) + 0.25),
        )
        t0 = time.perf_counter()
        fit = fit_spectrum([points], init, transitions, (EJb, ECb, ELb))
        dt = time.perf_counter() - t0
        err = max(abs(f - tp) / tp for f, tp in zip(fit, true_params, strict=False))
        out["fit_spectrum"] = {"time": dt, "best": list(fit), "max_rel_err": err}

    return out


def run(args) -> _RunReport:
    """Warm up and run benchmarks using attributes of args.

    args.quick can be any value: its truthiness selects reduced workloads,
    and its original value is retained without conversion. args.db is the
    macro database path, passed through unchanged; a falsey value disables
    macrobenchmarks. args.n_fluxs is an integer count of observed flux points,
    or None to use 30 points for quick workloads and 128 otherwise.

    Return the original report data for printing and JSON output. Benchmark
    failures propagate to the caller.
    """
    warm_up()
    results: _RunReport = {
        "git_sha": _git_sha(),
        "quick": args.quick,
        "micro": micro_benches(args.quick),
    }
    if args.db:
        results["macro"] = macro_benches(args.db, args.quick, args.n_fluxs)
    return results


def print_summary(r: _RunReport) -> None:
    """Print a run's timings in milliseconds (micro) and seconds (macro).

    Print other macro entries unchanged. Missing timing fields and incompatible
    arithmetic or formatting values raise their original errors.
    """
    print(f"git: {r.get('git_sha')}  quick={r.get('quick')}")
    print("-- micro (median seconds) --")
    for k, v in sorted(r.get("micro", {}).items()):
        print(f"  {k:45s} {v['median'] * 1000:8.3f} ms  (min {v['min'] * 1000:7.3f})")
    if "macro" in r:
        print("-- macro --")
        for k, v in r["macro"].items():
            if isinstance(v, dict) and "time" in v:
                print(f"  {k:25s} {v['time']:7.2f} s  err={v['max_rel_err']:.2e}")
            else:
                print(f"  {k}: {v}")


def print_compare(cur: _ComparisonReport, base: _ComparisonReport) -> None:
    """Print current versus baseline timings and percentage changes.

    Sections may be absent and entry payloads remain unrestricted. Skip non-dict
    entries and None timings; prefer median over time without validating values.
    Incompatible arithmetic or formatting and a zero baseline still raise.
    """
    print("-- compare vs baseline (neg = faster) --")
    section: Literal["micro", "macro"]
    for section in ("micro", "macro"):
        for k, v in cur.get(section, {}).items():
            if not isinstance(v, dict):
                continue
            bv = base.get(section, {}).get(k)
            if not isinstance(bv, dict):
                continue
            cur_t = v.get("median", v.get("time"))
            base_t = bv.get("median", bv.get("time"))
            if cur_t is None or base_t is None:
                continue
            pct = (cur_t - base_t) / base_t * 100.0
            print(
                f"  {section}/{k:40s} {base_t * 1000:9.2f} -> {cur_t * 1000:9.2f} ms  ({pct:+6.1f}%)"
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="Small shapes / fewer reps")
    p.add_argument("--db", type=str, default="Database/simulation/fluxonium_1.h5")
    p.add_argument(
        "--n-fluxs",
        type=int,
        default=128,
        help="Number of observed flux points for macro benchmark (default: 128)",
    )
    p.add_argument("--out", type=str, default=None, help="Write JSON to path")
    p.add_argument("--compare", type=str, default=None, help="Compare against JSON")
    args = p.parse_args()

    r = run(args)
    print_summary(r)

    if args.compare:
        with open(args.compare) as f:
            base = json.load(f)
        print_compare(r, base)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(r, f, indent=2)
        print(f"[wrote] {args.out}")


if __name__ == "__main__":
    main()
