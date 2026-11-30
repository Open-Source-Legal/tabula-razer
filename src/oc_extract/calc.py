"""Evaluate arithmetic the agent asks for, and nothing else.

Expressions are parsed with :mod:`ast` and walked by hand: numbers, the
operators ``+ - * / // **``, parentheses and a few functions. ``%`` is
refused rather than read as modulo, since ``5%`` is what a contract says and
not what Python means. Names,
attributes, subscripts, comprehensions, strings and keyword arguments are
rejected, so an expression cannot reach Python itself.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any, Union

from oc_extract.constants import (
    CALCULATION_PRECISION,
    CALCULATION_TOLERANCE,
    MAX_CALCULATION_EXPONENT,
    MAX_CALCULATION_MAGNITUDE,
    MAX_EXPRESSION_CHARS,
    MAX_EXPRESSION_NODES,
    MAX_ROUND_DIGITS,
)

Number = Union[int, float]


class CalculationError(ValueError):
    """The expression is not arithmetic this module evaluates."""


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _sum(*values: Number) -> Number:
    return math.fsum(values) if any(isinstance(v, float) for v in values) else sum(values)


def _round(value: Number, digits: Number = 0) -> Number:
    # round(5, -10**9) would spend minutes building a power of ten.
    if isinstance(digits, float) or abs(digits) > MAX_ROUND_DIGITS:
        raise CalculationError(
            f"round() takes a whole number of digits between -{MAX_ROUND_DIGITS} "
            f"and {MAX_ROUND_DIGITS}"
        )
    return round(value, digits) if digits else round(value)


_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": _round,
    "min": min,
    "max": max,
    "sum": _sum,
    "floor": math.floor,
    "ceil": math.ceil,
    "sqrt": math.sqrt,
}

#: Function names the ``calculate`` tool documents.
FUNCTION_NAMES: tuple[str, ...] = tuple(_FUNCTIONS)


def _number(value: Any) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculationError("Only numbers can be calculated with")
    if isinstance(value, float) and not math.isfinite(value):
        raise CalculationError("The result is not a finite number")
    if abs(value) > MAX_CALCULATION_MAGNITUDE:
        # Also stops a chain of powers before it builds an enormous integer.
        raise CalculationError("The result is too large")
    return value


def _evaluate(node: ast.AST) -> Number:
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_CALCULATION_EXPONENT:
                raise CalculationError("The exponent is too large")
            try:
                power = left**right
            except OverflowError:
                raise CalculationError("The result is too large") from None
            if isinstance(power, complex):
                # A negative base with a fractional exponent.
                raise CalculationError("The result is not a real number")
            return _number(power)
        function = _BINARY.get(type(node.op))
        if function is None:
            raise CalculationError(f"Unsupported operator {type(node.op).__name__}")
        return _number(function(left, right))
    if isinstance(node, ast.UnaryOp):
        unary = _UNARY.get(type(node.op))
        if unary is None:
            raise CalculationError(f"Unsupported operator {type(node.op).__name__}")
        return _number(unary(_evaluate(node.operand)))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculationError(
                "Unsupported function; available: " + ", ".join(FUNCTION_NAMES)
            )
        if node.keywords:
            raise CalculationError("Keyword arguments are not supported")
        arguments: list[Number] = []
        for argument in node.args:
            if isinstance(argument, (ast.Tuple, ast.List)):
                arguments.extend(_evaluate(item) for item in argument.elts)
            else:
                arguments.append(_evaluate(argument))
        if not arguments:
            raise CalculationError(f"{node.func.id}() needs at least one number")
        return _number(_FUNCTIONS[node.func.id](*arguments))
    raise CalculationError(
        f"Unsupported syntax ({type(node).__name__}); use numbers, + - * / // ** "
        "and parentheses"
    )


def evaluate(expression: str) -> Number:
    """The value of an arithmetic ``expression``.

    Floats are rounded to ``CALCULATION_PRECISION`` places, which removes
    binary noise (``0.1 + 0.2``) without changing any amount.

    Raises:
        CalculationError: the expression is too long, is not valid, uses
            anything but arithmetic, or does not produce a finite number.
    """
    text = expression.strip()
    if not text:
        raise CalculationError("The expression is empty")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise CalculationError(f"The expression is longer than {MAX_EXPRESSION_CHARS} characters")
    if "%" in text:
        raise CalculationError(
            "% is not supported: write a percentage as a decimal, e.g. 0.05 for 5%"
        )
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CalculationError(
            "Not a valid expression. Write plain numbers without currency symbols "
            "or thousands separators, e.g. 0.05 * 48000 * 18"
        ) from None
    if sum(1 for _ in ast.walk(tree)) > MAX_EXPRESSION_NODES:
        raise CalculationError("The expression has too many terms")
    try:
        value = _evaluate(tree.body)
    except CalculationError:
        raise
    except ZeroDivisionError:
        raise CalculationError("Division by zero") from None
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise CalculationError(f"Cannot evaluate: {exc}") from None
    if isinstance(value, float):
        value = round(value, CALCULATION_PRECISION)
    return value


def results_agree(left: Number, right: Number) -> bool:
    """Whether two results are the same number, up to float noise."""
    return math.isclose(left, right, rel_tol=CALCULATION_TOLERANCE, abs_tol=CALCULATION_TOLERANCE)


def normalize_expression(expression: str) -> str:
    """An expression without its whitespace, to compare two spellings."""
    return "".join(expression.split())
