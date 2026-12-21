"""Text of a fitted value with its error, shared by the two-qubit figures."""


def with_error(value: float, error: float, *, signed: bool = False) -> str:
    """Write value ± error, rounding both to the error's second significant digit.

    with_error(1.19537, 0.00153) gives "1.1954 ± 0.0015". Errors of 10 and more
    keep every digit before the decimal point. signed writes + before a positive
    value. A negative error or one that is not finite raises ValueError. An exact
    0 has no digits to follow, so the value then keeps six decimals.
    """
    if not 0 <= error < float("inf"):
        raise ValueError(f"error must be finite and not negative, got {error}")
    # The exponent of the rounded error also counts a carry such as 0.0996 → 0.10.
    decimals = max(0, 1 - int(f"{error:.1e}".split("e")[1])) if error else 6
    return f"{value:{'+' if signed else ''}.{decimals}f} ± {error:.{decimals}f}"
