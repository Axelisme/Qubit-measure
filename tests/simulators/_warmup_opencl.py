"""Tiny external OpenCL driver double used in the warmup interpreter."""

from pathlib import Path
from types import SimpleNamespace

VERSION_TEXT = "test"
device_type = SimpleNamespace(GPU=1)


class Error(Exception):
    """Stand-in for the optional driver's errors."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class Context:
    def __init__(self, devices):
        if Path("fail-context").exists():
            raise Error("test driver could not create a context", -34)
        self.devices = devices


class Program:
    def __init__(self, context, _source):
        self.context = context

    def build(self, *, options, devices, cache_dir):
        assert devices == self.context.devices
        assert Path(cache_dir).is_dir()
        with Path("opencl-builds").open("a", encoding="utf-8") as builds:
            print(" ".join(options), file=builds)
        if "-DDP54=0" in options and Path("fail-dop853").exists():
            raise Error("temporary compiler rejection", -11)
        return self


def get_platforms():
    """Log device discovery; expose a build-capable double unless turned off."""
    Path("opencl-discovery").touch()
    if Path("no-platform").exists():
        raise Error("test host has no OpenCL platform", -1001)
    platform = SimpleNamespace(vendor="test", name="test")
    device = SimpleNamespace(
        platform=platform,
        vendor="test",
        name="test",
        version="1",
        driver_version="1",
        extensions="cl_khr_fp64",
        max_work_group_size=128,
        max_work_item_sizes=(128,),
    )
    platform.get_devices = lambda *, device_type: (
        [] if Path("no-gpu").exists() else [device]
    )
    return [platform]
