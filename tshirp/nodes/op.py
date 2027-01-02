from .base import *
from .base import _repr



def _resolve_input(i: AudioArg) -> str | float | int:
    if isinstance(i, AudioNode):
        return i.output_name
    elif isinstance(i, OutputRef):
        return i.id_name
    else:
        return i


class Op1Node(AudioNode):

    def __init__(self, a, op: str):
        super().__init__()
        self.a = a
        self.op = op

    def __repr__(self):
        return self.op.format(repr(self.a))

    def _ast_statements(self) -> list[ast.stmt]:
        a = _resolve_input(self.a)
        return ast.parse(f"{self.output_name} = {self.op.format(str(a))}").body


class Op2Node(AudioNode):
    left: Parameter
    right: Parameter
    op: Parameter

    AST_OPS = {
        "+": ast.Add,
        "-": ast.Sub,
        "*": ast.Mult,
        "/": ast.Div,
        "%": ast.Mod,
        "**": ast.Pow,
        "==": ast.Eq,
        "!=": ast.NotEq,
        ">": ast.Gt,
        ">=": ast.GtE,
        "<": ast.Lt,
        "<=": ast.LtE,
        "|": ast.BitOr,
        "&": ast.BitAnd,
    }

    def __init__(self, left: AudioArg, op: str, right: AudioArg):
        super().__init__()
        self.left = left
        self.op = op
        self.right = right

    def _repr(self, seen: "set[AudioNode]"):
        return f"{_repr(self.left, seen)} {self.op} {_repr(self.right, seen)}"

    def _ast_statements(self) -> list[ast.stmt]:
        left = _resolve_input(self.left)
        right = _resolve_input(self.right)

        if self.op in ("==", "!=", ">", ">=", "<", "<="):
            expr = f"np.float32({left} {self.op} {right})"
        elif self.op in ("|", "&"):
            expr = f"np.int64({left}) {self.op} np.int64({right})"
        else:
            expr = f"{left} {self.op} {right}"

        return ast.parse(f"{self.output_name} = {expr}").body
