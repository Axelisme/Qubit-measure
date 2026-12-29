"""Preparation indices of single-shot T1 experiments."""


def require_two_preparations(shape: tuple[int, ...]) -> None:
    """Require axis 1 to contain both T1 branches (0 without π, 1 with π)."""
    if shape[1:2] != (2,):
        raise ValueError(
            "Class counts require two preparation indices (0 without π, 1 with π)"
        )
