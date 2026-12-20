"""Restricted shared scalar expressions, evaluated by simpleeval.

Inputs use registered math functions, captured parameter paths and constants.
Dotted paths are owner-resolved data references, not Python attribute access.
Subscripts read lists by integer index and mappings by string key. Strings and
containers are intermediate values only, except a standalone $alias name.
Arbitrary calls, Python attributes and slices are not part of this language.
"""

from __future__ import annotations

import ast
import io
import math
import tokenize
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from simpleeval import DEFAULT_OPERATORS, InvalidExpression, SimpleEval, safe_power

from zcu_tools.core.complex_codec import decode_complex
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session.parameters import ModuleSlotError
from zcu_tools.resources.entry import AliasReference, RoleResolutionError
from zcu_tools.resources.entry.errors import AliasSyntaxError

if TYPE_CHECKING:
    from zcu_tools.gui.session.types import DocumentSetCapture


class ExpressionError(InvalidInputError):
    """An expression is invalid, unlike a failure of its source provider."""


Scalar = int | float | complex
_MAX_TEXT = 4096
_MAX_NODES = 512
_MAX_DEPTH = 64
_MAX_INTEGER_BITS = 4096
_MAX_EXPONENT = 1024
_FUNCTIONS: dict[str, Callable[..., object]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "min": min,
    "max": max,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_OPERATOR_TYPES = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitXor,
    ast.UAdd,
    ast.USub,
)
_ALLOWED_NODES = (
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Attribute,
    ast.Load,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Subscript,
    *_OPERATOR_TYPES,
)


@dataclass(frozen=True)
class EvalRef:
    """Unresolved field expression, accepted at apply time.

    expr is scalar expression text. type_ is int or float. minimum and maximum
    are inclusive bounds in the field's units. This marker neither persists nor
    depends on cfg EvalValue or app-specific machinery.
    """

    expr: str
    type_: type
    minimum: float
    maximum: float

    def in_range(self, value: float) -> bool:
        """Return whether value, in the field's units, is within the inclusive bounds."""
        return self.minimum <= value <= self.maximum


def resolve_eval_ref(
    ref: EvalRef, parameters: DocumentSetCapture | None
) -> int | float:
    """Resolve an apply-time expression to its target int/float and inclusive bounds.

    ref carries the expression, target type and bounds in the field's own units.
    parameters is a fixed capture; None permits pure arithmetic only. Invalid
    expressions, coercions or out-of-range values raise ExpressionError; the
    range error names both bounds. Source provider failures propagate. This
    function changes no state and emits no events.
    """
    resolved = coerce_eval_result(
        evaluate_numeric_expr(ref.expr, parameters), ref.type_
    )
    if not ref.in_range(resolved):
        raise ExpressionError(
            f"value {resolved} out of range [{ref.minimum}, {ref.maximum}]"
        )
    return resolved


def evaluate_numeric_expr(expr: str, parameters: DocumentSetCapture | None) -> float:
    """Evaluate finite real arithmetic over captured parameter paths.

    Accept the same functions, captured list/mapping subscripts and numeric
    limits as evaluate_scalar_expr, but reject complex values and alias names.
    None permits pure calculation only; parameter/library paths raise
    ExpressionError. Invalid paths, grammar and arithmetic also raise
    ExpressionError. Unexpected source/provider failures propagate unchanged.
    """
    value = evaluate_scalar_expr(expr, parameters)
    if isinstance(value, (complex, str)):
        raise ExpressionError("Expression must resolve to a real number")
    try:
        return float(value)
    except OverflowError as exc:
        raise ExpressionError(
            "Expression result exceeds the real number range"
        ) from exc


def evaluate_scalar_expr(
    expr: str, parameters: DocumentSetCapture | None
) -> Scalar | str:
    """Evaluate arithmetic paths or a standalone $alias name string.

    A standalone $alias returns its fixed resolved component/device name.
    Bare alias names cannot enter arithmetic, functions, subscripts or
    interpolation. Name reads need a context and reject missing/unbound aliases
    with an alias-naming error.

    None permits pure calculation only; parameter/library references raise
    ExpressionError. Resolve paths through DocumentSetCapture, never the live
    session. Retain numeric limits, math functions, constants and XOR semantics.
    min(a, b, ...) and max(a, b, ...) require at least two numeric arguments;
    values without native ordering (such as complex numbers) raise ExpressionError.
    Subscripts read captured lists with integer indexes (not bool or float),
    including negative indexes, and mappings with string keys. Indexes/keys can
    themselves be expressions, such as $mux.wiring.ro_ch[1 + 1] or
    $qubit.flux.period[$qubit.flux_dev]. String literals and captured strings
    serve only as keys, never arithmetic operands or final numeric results.
    Containers serve only as intermediate values. Slices remain unsupported.
    Out-of-range indexes, missing keys and wrong container/key types raise
    ExpressionError. All numeric operands and selected values retain size and
    finiteness checks; min/max do not accept an iterable-only call.
    Parameter complex tags decode through the shared scalar codec; the captured
    context itself still returns raw YAML. Malformed tags raise ExpressionError
    naming the path and retain the codec error as cause. Strings are not decoded.
    Invalid grammar, missing/non-numeric paths, unset/dangling module slots and
    arithmetic failures raise ExpressionError. Slot errors retain their path and
    reason; unexpected source failures propagate unchanged.
    """
    tree = _parse_expression(expr)
    if isinstance(tree.body, ast.Name) and tree.body.id.startswith("$"):
        return _read_alias_name(tree.body.id, parameters)
    paths: dict[str, object] = {}
    resolve_path = _parameter_reader(parameters)

    # Replace paths and subscripts before simpleeval can apply Python access rules.
    class CapturePaths(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.Name:
            parts: list[str] = []
            root: ast.expr = node
            while isinstance(root, ast.Attribute):
                parts.append(root.attr)
                root = root.value
            if not isinstance(root, ast.Name):
                raise ExpressionError("Parameter paths must start with a name")
            path = ".".join([root.id, *reversed(parts)])
            name = f"__parameter_{len(paths)}"
            paths[name] = resolve_path(path)
            return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)

        def visit_Subscript(self, node: ast.Subscript) -> ast.Call:
            # This internal call is inserted only after the authored AST is validated.
            self.generic_visit(node)
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__subscript", ctx=ast.Load()),
                    args=[node.value, node.slice],
                    keywords=[],
                ),
                node,
            )

    CapturePaths().visit(tree)

    def lookup(node: ast.Name) -> object:
        if node.id in paths:
            return paths[node.id]
        if node.id in _FUNCTIONS:
            raise ExpressionError(f"Function {node.id!r} must be called")
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        value = resolve_path(node.id)
        if node.id.startswith("$"):
            # Bare alias names remain exclusive to the standalone name expression.
            return _number(value, f"Parameter path {node.id!r}")
        return value

    operators = {
        kind: _checked(_power if kind is ast.Pow else DEFAULT_OPERATORS[kind])
        for kind in _OPERATOR_TYPES
    }
    functions = {name: _checked(function) for name, function in _FUNCTIONS.items()}
    evaluator = SimpleEval(
        operators=operators,
        functions={**functions, "__subscript": _subscript},
        names=lookup,
    )
    try:
        result = evaluator.eval(expr, previously_parsed=tree.body)
    except InvalidExpression as exc:
        raise ExpressionError(str(exc)) from exc
    return _number(result, "Expression result")


def _read_alias_name(alias: str, parameters: DocumentSetCapture | None) -> str:
    """Translate name-read errors at the expression boundary, not source faults."""
    if parameters is None:
        raise ExpressionError(f"Alias {alias!r} requires a context")
    try:
        name = parameters.value(alias)
    except RoleResolutionError as exc:
        # The alias owner's message already names $alias and its remedy.
        raise ExpressionError(str(exc)) from exc
    except (ValueError, InvalidInputError) as exc:
        raise ExpressionError(f"Invalid alias {alias!r}: {exc}") from exc
    if not isinstance(name, str):
        raise ExpressionError(f"Alias {alias!r} must resolve to a name")
    return name


def coerce_eval_result(value: float, type_: type) -> int | float:
    """Coerce an evaluated float to the target scalar type without surprises."""
    _number(value, "Expression result")
    if type_ is float:
        return float(value)
    if type_ is int:
        if not float(value).is_integer():
            raise ExpressionError(f"Expression result {value!r} is not an integer")
        return int(value)
    raise ExpressionError(f"Eval mode only supports int or float, got {type_!r}")


def _parse_expression(expr: str) -> ast.Expression:
    if not expr.strip():
        raise ExpressionError("Expression must not be empty")
    if len(expr) > _MAX_TEXT:
        raise ExpressionError("Expression exceeds the text length limit")
    try:
        python_expr, aliases = _alias_syntax(expr)
        tree = ast.parse(python_expr, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ExpressionError(f"Invalid expression syntax: {expr!r}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.lineno, node.col_offset) in aliases:
            node.id = aliases[node.lineno, node.col_offset]
    pending: list[tuple[ast.AST, int]] = [(tree, 0)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ExpressionError("Expression exceeds the syntax complexity limit")
        if not isinstance(node, _ALLOWED_NODES):
            raise ExpressionError(
                f"Unsupported expression syntax: {type(node).__name__}"
            )
        if isinstance(node, ast.Constant) and not isinstance(node.value, str):
            _number(node.value, "Expression constant")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _FUNCTIONS
            or node.keywords
        ):
            raise ExpressionError("Unsupported expression syntax: function call")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("min", "max")
            and len(node.args) < 2
        ):
            raise ExpressionError("min/max require at least two numeric arguments")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return tree


def _alias_syntax(expr: str) -> tuple[str, dict[tuple[int, int], str]]:
    """Translate lexical $alias roots; AST handles paths and arithmetic."""
    lines = expr.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    except (tokenize.TokenError, IndentationError) as exc:
        raise ExpressionError(f"Invalid expression syntax: {expr!r}") from exc
    aliases: dict[tuple[int, int], str] = {}
    characters = list(expr)
    for index, token in enumerate(tokens):
        if token.string != "$" or token.type not in (tokenize.OP, tokenize.ERRORTOKEN):
            continue
        following = tokens[index + 1 : index + 2]
        if (
            not following
            or following[0].type != tokenize.NAME
            or following[0].start != token.end
        ):
            raise ExpressionError("Alias references require adjacent $alias")
        dotted = tokens[index + 2 : index + 4]
        if (
            dotted
            and dotted[0].string == "."
            and (
                len(dotted) != 2
                or dotted[0].start != following[0].end
                or dotted[1].type != tokenize.NAME
                or dotted[1].start != dotted[0].end
            )
        ):
            raise ExpressionError("Alias paths require adjacent $alias.path")
        try:
            reference = AliasReference.parse("$" + following[0].string)
        except AliasSyntaxError as exc:
            raise ExpressionError(str(exc)) from exc
        line, column = token.start
        byte_column = len(lines[line - 1][:column].encode("utf-8"))
        aliases[line, byte_column] = f"${reference.alias}"
        characters[offsets[line - 1] + column] = "_"
    return "".join(characters), aliases


def _parameter_reader(
    parameters: DocumentSetCapture | None,
) -> Callable[[str], object]:
    """Read aliases from parameters and bare paths from one concrete-only view.

    Construct the bare view lazily once per evaluation. Missing/invalid paths
    become ExpressionError; source/provider faults retain their classification.
    """
    concrete_parameters: DocumentSetCapture | None = None

    def read(path: str) -> object:
        nonlocal concrete_parameters
        if parameters is None:
            raise ExpressionError(f"Parameter path {path!r} requires a context")
        try:
            if path.startswith("$"):
                result = parameters.lookup(path)
            else:
                # Bare paths must not expand $alias references stored in module slots.
                if concrete_parameters is None:
                    concrete_parameters = parameters.bind_aliases({})
                result = concrete_parameters.lookup(path)
        except (ValueError, InvalidInputError, ModuleSlotError) as exc:
            raise ExpressionError(f"Invalid parameter path {path!r}: {exc}") from exc
        if not result.present:
            raise ExpressionError(f"Invalid parameter path {path!r}: missing parameter")
        return _parameter_value(result.value, path)

    return read


def _parameter_value(value: object, path: str) -> object:
    if isinstance(value, dict) and "__complex__" in value:
        try:
            value = decode_complex(value)
        except (ValueError, OverflowError) as exc:
            raise ExpressionError(
                f"Invalid complex tag at parameter path {path!r}: {exc}"
            ) from exc
    if isinstance(value, (str, list, Mapping)):
        return value
    return _number(value, f"Parameter path {path!r}")


def _subscript(value: object, key: object) -> object:
    try:
        if isinstance(value, list):
            if isinstance(key, bool) or not isinstance(key, int):
                raise ExpressionError("List index must be an integer")
            result = value[key]
        elif isinstance(value, Mapping):
            if not isinstance(key, str):
                raise ExpressionError("Mapping key must be a string")
            result = value[key]
        else:
            raise ExpressionError("Subscript requires a list or mapping")
    except (IndexError, KeyError) as exc:
        raise ExpressionError(f"Invalid subscript {key!r}: {exc}") from exc
    return _parameter_value(result, "subscript")


def _number(value: object, label: str) -> Scalar:
    if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
        raise ExpressionError(f"{label} is not numeric")
    if isinstance(value, int):
        if value.bit_length() > _MAX_INTEGER_BITS:
            raise ExpressionError(f"{label} exceeds the integer size limit")
    elif not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ExpressionError(f"{label} must be finite")
    return value


def _checked(function: Callable[..., object]) -> Callable[..., Scalar]:
    def call(*args: object) -> Scalar:
        numbers = [_number(arg, "Expression operand") for arg in args]
        try:
            result = function(*numbers)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise ExpressionError(f"Expression arithmetic failed: {exc}") from exc
        return _number(result, "Expression result")

    return call


def _power(base: Scalar, exponent: Scalar) -> Scalar:
    if abs(exponent) > _MAX_EXPONENT:
        raise ExpressionError("Expression exceeds the exponent limit")
    if (
        isinstance(base, int)
        and isinstance(exponent, int)
        and exponent > 0
        and max(0, abs(base).bit_length() - 1) * exponent > _MAX_INTEGER_BITS
    ):
        raise ExpressionError("Expression exceeds the integer size limit")
    return _number(safe_power(base, exponent), "Power result")
