from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from zcu_tools.device import DeviceManager


def gc_collect(*, verbose: bool = True) -> None:
    """Clear all matplotlib figures and run garbage collection to free memory."""
    plt.close("all")
    gc_num = gc.collect()
    if verbose:
        print(f"Garbage collection done. Collected {gc_num} objects.")


def savefig(fig: Figure, filepath: str, *, close_after: bool = True, **kwargs) -> None:
    """Save a matplotlib figure, creating parent directories if necessary. close the figure after saving to free memory."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, **kwargs)
    if close_after:
        plt.close(fig)


def dump_device_info(path: str | Path, device_manager: DeviceManager) -> None:
    info_snapshot = {
        name: info.to_dict() for name, info in device_manager.get_all_info().items()
    }
    with open(str(path), "w") as f:
        json.dump(info_snapshot, f, indent=2)
