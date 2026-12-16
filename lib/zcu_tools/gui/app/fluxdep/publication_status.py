"""Interactive page publication status and synchronous write-failure tracking."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

PageName = Literal["align", "sample", "filter"]
"""Align and Sample are per spectrum; Filter is joint across spectra."""


@dataclass(frozen=True, slots=True)
class PageStatus:
    """Publication status of an interactive stage.

    computing means the newest TwoTone point calculation has not settled.
    unpublished_reason is the last failed attempt's message, or None.
    """

    computing: bool = False
    unpublished_reason: str | None = None

    @classmethod
    def failed(cls, error: BaseException) -> PageStatus:
        """Report the error message, or its type when it has no message."""
        return cls(unpublished_reason=str(error) or type(error).__name__)


class SyncPublicationFailures:
    """Record the owner's Align, OneTone and Filter write failures."""

    def __init__(self) -> None:
        self._failures: dict[tuple[PageName, str | None], PageStatus] = {}

    def attempt(
        self, page: PageName, name: str | None, publish: Callable[[], object]
    ) -> bool:
        """Attempt a write, logging any exception without discarding the edits.

        Use the spectrum name for Align or Sample and None for Filter.
        A success clears the failed write. Return whether the visible status changed.
        """
        key = (page, name)
        previous = self._failures.get(key)
        try:
            publish()
        except Exception as exc:
            target = page if name is None else f"{page} for {name!r}"
            logger.exception("Could not publish %s", target)
            status = PageStatus.failed(exc)
            self._failures[key] = status
            return status != previous
        return self.clear_failure(page, name)

    def read(self, page: PageName, name: str | None) -> PageStatus:
        """Return idle status or the last write failure for the requested page."""
        return self._failures.get((page, name), PageStatus())

    def clear_failure(self, page: PageName, name: str | None) -> bool:
        """Forget a page's failed write and return whether one was recorded."""
        return self._failures.pop((page, name), None) is not None

    def forget_spectrum(self, name: str) -> None:
        """Drop failures for the removed spectrum; leave joint Filter alone."""
        self.clear_failure("align", name)
        self.clear_failure("sample", name)

    def clear(self) -> None:
        """Forget all recorded failures when the owner disposes its pages."""
        self._failures.clear()
