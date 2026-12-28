"""Export a historical mean-only Amp Rabi Native file as CSV."""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from zcu_tools.datafile.container import load

_EXPERIMENT = "twotone/ge/rabi_gain"


def _export(source: Path, destination: Path) -> None:
    stored = load(source)
    experiment = stored.docs.get("metadata", {}).get("experiment")
    if experiment != _EXPERIMENT:
        raise ValueError(
            f"{source}: /docs/metadata experiment {experiment!r}; expected {_EXPERIMENT!r}"
        )
    if set(stored.vars) != {"data"}:
        raise ValueError(
            f"{source}: expected /vars to contain only 'data'; got {sorted(stored.vars)}"
        )
    data = stored.vars["data"]
    if len(data.axes) != 1 or data.values.dtype.kind != "c" or data.unit != "a.u.":
        raise ValueError(
            f"{source}: /vars/data must be one-dimensional complex IQ in a.u."
        )
    (axis,) = data.axes
    if (axis.name, axis.unit) != ("Gain", "") or axis.values.dtype.kind not in "iuf":
        raise ValueError(
            f"{source}: /vars/data must have one real, unitless 'Gain' axis"
        )
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("gain", "mean_i", "mean_q"))
        writer.writerows(
            zip(axis.values, np.real(data.values), np.imag(data.values), strict=True)
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Export one Native SOURCE to a new DESTINATION with gain, mean I and mean Q.

    SOURCE must be major-3 Native with the historical Amp Rabi tag and only
    the one-axis complex mean. No experiment cfg is required. argv excludes
    the program name. Return 0 on success or 2 with an error on stderr for
    rejected input or I/O errors. Never replace an existing file.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="historical Native data.h5")
    parser.add_argument("destination", type=Path, help="new CSV output path")
    args = parser.parse_args(argv)
    try:
        _export(args.source, args.destination)
    except (OSError, ValueError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
