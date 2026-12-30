"""Show recorded UTC instants in this computer's time zone."""

from datetime import datetime
from typing import Annotated

from pydantic import AwareDatetime, Field

RecordedTime = Annotated[AwareDatetime, Field(strict=False)]
"""A time read from saved metadata, whose ISO text a strict model would refuse."""


def local_time(instant: datetime | None, unknown: str = "") -> str:
    """Return instant as local "2026-10-09 07:00:00", or unknown for None."""
    return unknown if instant is None else f"{instant.astimezone():%Y-%m-%d %H:%M:%S}"
