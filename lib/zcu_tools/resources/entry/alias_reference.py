"""Parse references to aliases in entry data and its consumers."""

from __future__ import annotations

from dataclasses import dataclass

from .errors import AliasSyntaxError


def is_public_identifier(text: str) -> bool:
    """Return whether text is a Python identifier without a leading underscore.

    This checks identifier shape only. Keywords and names reserved by a
    particular consumer are not excluded.
    """
    return text.isidentifier() and not text.startswith("_")


@dataclass(frozen=True)
class AliasReference:
    """An alias root and optional dotted path, without looking up a binding.

    alias is the Python identifier after $, without a leading underscore.
    path is the original suffix of nonempty dot-separated segments, or "" for
    a bare reference. Construct this value directly only with already checked
    fields; use parse for input text.
    """

    alias: str
    path: str

    @classmethod
    def parse(cls, text: str) -> AliasReference:
        """Parse $alias or $alias.path without stripping or normalizing text.

        The alias must be a public identifier. Path segments must be nonempty;
        the consumer determines whether their contents are valid. Raise
        AliasSyntaxError for a missing $, invalid alias, or empty segment.
        No alias table or document is read.
        """
        root, separator, path = text.partition(".")
        alias = root.removeprefix("$")
        if (
            alias == root
            or not is_public_identifier(alias)
            or (separator and not all(path.split(".")))
        ):
            raise AliasSyntaxError(f"Expected $alias or $alias.path: {text!r}")
        return cls(alias, path)
