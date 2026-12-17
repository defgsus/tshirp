import ast

from .base import *


class Op1Node(AudioNode):

    def __init__(self, a, op: str):
        super().__init__()
        self.a = a
        self.op = op

    def __repr__(self):
        return self.op.format(repr(self.a))

    def _ast_statements(self) -> list[ast.stmt]:
        a = self.a.output_name if isinstance(self.a, AudioNode) else self.a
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

    def _ast_statements(self) -> list[ast.stmt]:
        left = self.left.output_name if isinstance(self.left, AudioNode) else self.left
        right = self.right.output_name if isinstance(self.right, AudioNode) else self.right

        if self.op in ("==", "!=", ">", ">=", "<", "<="):
            expr = f"np.float32({left} {self.op} {right})"
        elif self.op in ("|", "&"):
            expr = f"np.int64({left}) {self.op} np.int64({right})"
        else:
            expr = f"{left} {self.op} {right}"

        return ast.parse(f"{self.output_name} = {expr}").body

        left = self.left.output_expr() if isinstance(self.left, AudioNode) else ast.Constant(self.left)
        right = self.right.output_expr() if isinstance(self.right, AudioNode) else ast.Constant(self.right)
        op = self.AST_OPS[self.op]

        if issubclass(op, ast.cmpop):
            expr = ast.Compare(left, [op()], [right])
        elif self.op in ("|", "&"):
            expr = ast.BinOp(
                ast.Call(ast.Attribute(ast.Name("np"), "int64"), [left], []),
                op(),
                ast.Call(ast.Attribute(ast.Name("np"), "int64"), [right], []),
            )
        else:
            expr = ast.BinOp(left, op(), right)

        return [
            ast.Assign(
                [self.output_expr()],
                expr,
                lineno=1,
            )
        ]
