"""Append-only JSON records of a component, and the flux of their rows."""

from .jsonl import JsonlRecordTable
from .projection import flux_from_frame

__all__ = ["JsonlRecordTable", "flux_from_frame"]
