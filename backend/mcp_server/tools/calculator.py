"""Safe arithmetic calculator tool using Python AST evaluation (never eval)."""

import ast
import math
import operator
from typing import Any, Callable, Dict

ALLOWED_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

ALLOWED_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

ALLOWED_FUNCTIONS: Dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}

ALLOWED_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT_ABS = 1000


def _eval_ast_node(node: ast.AST) -> float:
    """Recursively evaluate a whitelisted AST arithmetic node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in ALLOWED_CONSTANTS:
            return ALLOWED_CONSTANTS[node.id]
        raise ValueError(f"Unknown identifier: '{node.id}'")

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return ALLOWED_UNARY_OPS[op_type](_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_BIN_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow and abs(right) > MAX_EXPONENT_ABS:
            raise ValueError(f"Exponent magnitude exceeds safe limit ({MAX_EXPONENT_ABS}).")
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        return ALLOWED_BIN_OPS[op_type](left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            func_name = getattr(node.func, "id", type(node.func).__name__)
            raise ValueError(f"Function '{func_name}' is not permitted.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator expressions.")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(ALLOWED_FUNCTIONS[node.func.id](*args))

    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def run_calculator(expression: str) -> Dict[str, Any]:
    """Safely evaluate an arithmetic expression and return a structured result."""
    cleaned = expression.strip()
    if not cleaned:
        return {
            "success": False,
            "expression": expression,
            "result": None,
            "error": "Expression cannot be empty.",
        }

    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        return {
            "success": False,
            "expression": cleaned,
            "result": None,
            "error": f"Expression exceeds maximum length of {MAX_EXPRESSION_LENGTH} characters.",
        }

    try:
        parsed = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(parsed)
        if math.isnan(value) or math.isinf(value):
            raise ValueError("Result is not a finite number.")
        formatted: int | float = int(value) if value.is_integer() else round(value, 10)
        return {
            "success": True,
            "expression": cleaned,
            "result": formatted,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "expression": cleaned,
            "result": None,
            "error": str(exc),
        }
