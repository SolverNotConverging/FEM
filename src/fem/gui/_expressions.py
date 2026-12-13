"""Small arithmetic language shared by the parameter editor and script exporter."""

import ast
import graphlib
import keyword
import math
import operator


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: math.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _parse(text):
    if not isinstance(text, str) or not 0 < len(text) <= 256 or not text.isascii():
        raise ValueError("Enter an arithmetic expression of up to 256 ASCII characters.")
    try:
        root = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid expression {text!r}.") from exc
    for node in ast.walk(root):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Bound exponentiation to floating-point arithmetic in both execution paths.
            node.value = float(node.value)
        elif isinstance(node, (ast.Name, ast.Load, ast.BinOp, ast.UnaryOp)):
            continue
        elif type(node) not in _BINARY and type(node) not in _UNARY:
            raise ValueError(f"Use only parameters, numbers, brackets and + - * / ** in {text!r}.")
    return root


def _calculate(node, parameters):
    if isinstance(node, ast.Constant):
        value = node.value
    elif isinstance(node, ast.Name):
        if node.id not in parameters:
            raise ValueError(f"Unknown parameter {node.id!r}.")
        value = parameters[node.id]
    elif isinstance(node, ast.UnaryOp):
        value = _UNARY[type(node.op)](_calculate(node.operand, parameters))
    else:
        value = _BINARY[type(node.op)](
            _calculate(node.left, parameters), _calculate(node.right, parameters)
        )
    if not math.isfinite(value):
        raise ArithmeticError
    return value


def resolve_expression(expression: str, parameters: dict[str, float]) -> float:
    """Evaluate in display units, without executing project code."""
    try:
        return _calculate(_parse(expression), parameters)
    except ArithmeticError as exc:
        raise ValueError(f"Non-finite value or division by zero in {expression!r}.") from exc


def parameter_values(parameters):
    """Return values in dependency order, allowing forward references in the table."""
    definitions = {}
    dependencies = {}
    for item in parameters:
        name = item.name
        if (
            not isinstance(name, str)
            or not name.isascii()
            or not name.isidentifier()
            or keyword.iskeyword(name)
        ):
            raise ValueError(f"Invalid parameter name {name!r}. Use a Python identifier.")
        if name in definitions:
            raise ValueError(f"Duplicate parameter {name!r}.")
        definitions[name] = item.expression
        dependencies[name] = [
            node.id for node in ast.walk(_parse(item.expression)) if isinstance(node, ast.Name)
        ]
    values = {}
    try:
        for name in graphlib.TopologicalSorter(dependencies).static_order():
            if name not in definitions:
                raise ValueError(f"Unknown parameter {name!r}.")
            values[name] = resolve_expression(definitions[name], values)
    except graphlib.CycleError as exc:
        raise ValueError("Circular parameters: " + " → ".join(exc.args[1])) from exc
    return values


def python_expression(text):
    """Emit only validated syntax, prefixing symbols to avoid collisions with script names."""
    node = _parse(text)
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            child.id = "p_" + child.id
    return ast.unparse(node)
