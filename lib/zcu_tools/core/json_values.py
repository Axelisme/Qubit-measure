"""Equality for authored JSON values without Python's bool/number coercion."""


def json_values_equal(left: object, right: object) -> bool:
    """Compare JSON trees by value, keeping booleans distinct from numbers.

    Integer and float representations of the same number compare equal.
    Plain dictionaries and lists compare recursively. Non-JSON objects keep
    Python equality; errors from their equality methods may propagate.
    """
    if left is right:
        return True
    if (type(left) is bool and type(right) in (int, float)) or (
        type(right) is bool and type(left) in (int, float)
    ):
        return False
    if type(left) is dict and type(right) is dict:
        return left.keys() == right.keys() and all(
            json_values_equal(value, right[key]) for key, value in left.items()
        )
    if type(left) is list and type(right) is list:
        return len(left) == len(right) and all(
            json_values_equal(old, new) for old, new in zip(left, right, strict=True)
        )
    return bool(left == right)
