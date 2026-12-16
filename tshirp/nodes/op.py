import ast

from .base import *


class Op1Node(AudioNode):

    def __init__(self, a, op: str):
        super().__init__()
        self.a = a
        self.op = op

    def __repr__(self):
        return self.op.format(repr(self.a))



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
        "or": ast.BitOr,
        "and": ast.BitAnd,
    }

    def __init__(self, left: AudioArg, op: str, right: AudioArg):
        super().__init__()
        self.left = left
        self.op = op
        self.right = right

    def get_code(self) -> NodeCodeAST:
        left = self.left.output_expr() if isinstance(self.left, AudioNode) else ast.Constant(self.left)
        right = self.right.output_expr() if isinstance(self.right, AudioNode) else ast.Constant(self.right)
        op = self.AST_OPS[self.op]
        return NodeCodeAST(
            statements= [
                ast.Assign(
                    [self.output_expr()],
                    ast.BinOp(left, op(), right)
                )
            ],
            state_vars={},
        )
