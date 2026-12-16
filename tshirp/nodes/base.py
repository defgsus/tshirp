import ast
import textwrap
import inspect
import dataclasses
from typing import Any, Type

import numpy.typing as npt
import numpy as np


AudioArray = npt.NDArray[np.float32]
AudioArg = "int | float | AudioNode"
VariableType = float | int | tuple[int] | list[int]

class Global(Any):
    pass
class Constant(Any):
    pass
class Parameter(Any):
    pass
class State(Any):
    pass


@dataclasses.dataclass
class NodeCodeAST:
    statements: list[ast.stmt]
    state_vars: dict[str, int | float]


static_id_counter: int = 0


class AudioNode:
    sample_rate: Global
    channel: Global

    _trigger_stack: list["AudioNode"] = []

    def __init__(self):
        global static_id_counter
        static_id_counter += 1
        self.id = static_id_counter
        self.sample_rate = 48000
        self.channel = 0
        self.output: float = 0.
        self._extra_output_state_vars: set[str] = set()

    def __repr__(self):
        args = ", ".join(
            f"{key}={repr(value)}"
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        )
        return f"{self.__class__.__name__}({args})"

    def __call__(self):
        """
        Override to implement the functionality for this node.
        Read constants, states, parameters.
        Write result to self.output
        """
        raise NotImplementedError

    def parameters(self) -> list[str]:
        return self._annotations(Parameter)

    def _annotations(self, cls: Type) -> list[str]:
        ret = []
        for c in self.__class__.mro():
            annot = getattr(c, "__annotations__", {})
            for name, typ in annot.items():
                if issubclass(typ, cls) and name not in ret:
                    ret.append(name)
        return ret

    def output_expr(self) -> ast.expr:
        return ast.Name(id=f"output_{self.id}", ctx=ast.Load())

    def get_code(self) -> NodeCodeAST:
        from ..compiler import CodeRewriter
        src = textwrap.dedent(inspect.getsource(type(self).__call__))
        rewriter = CodeRewriter(self)
        fn = ast.parse(src).body[0]
        fn = rewriter.visit(fn)
        return NodeCodeAST(
            statements=fn.body,
            state_vars=rewriter.state_variables,
        )

    def parents(self) -> "list[AudioNode]":
        """
        Get all contained AudioNodes, this includes:
        - AudioNode members
        - lists/tuples of AudioNodes
        as long as they do not start with "_"
        """
        ret = []
        ret_set = set()
        for key, value in self.__dict__.items():
            if not key.startswith("_"):
                if isinstance(value, AudioNode):
                    if value not in ret_set:
                        ret.append(value)
                        ret_set.add(value)
                if isinstance(value, (list, tuple)):
                    for v in value:
                        if isinstance(v, AudioNode) and v not in ret_set:
                            ret.append(v)
                            ret_set.add(v)
        return ret

    def to_code(self) -> str:
        """
        Little debugging helper that returns the generated code
        """
        from ..compiler import get_node_code
        code = get_node_code(self)
        return code.code

    def _add_output_state(self, name: str):
        """
        Store the output to this state variable as well.
        :param name: variable name
        """
        self._extra_output_state_vars.add(name)

    @classmethod
    def _push_trigger(cls, node: "AudioNode"):
        cls._trigger_stack.append(node)

    @classmethod
    def _pop_trigger(cls):
        if cls._trigger_stack:
            cls._trigger_stack.pop()

    @classmethod
    def _current_trigger(cls) -> "AudioNode | None":
        return cls._trigger_stack[-1] if cls._trigger_stack else None

    def __hash__(self):
        return self.id

    def __add__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "+", other)

    def __radd__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(other, "+", self)

    def __sub__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "-", other)

    def __rsub__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(other, "-", self)

    def __mul__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "*", other)

    def __rmul__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(other, "*", self)

    def __truediv__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "/", other)

    def __rtruediv__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(other, "/", self)

    def __pow__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "**", other)

    def __rpow__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(other, "**", self)

    def __mod__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "%", other)

    def __rmod__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(other, "%", self)

    def __neg__(self):
        from .op import Op1Node
        return Op1Node(self, "-{}")

    def __abs__(self):
        from .op import Op1Node
        return Op1Node(self, "abs({})")

    def __round__(self, n: int | None = None):
        from .op import Op1Node
        return Op1Node(self, f"round({{}}, {n})" if n is not None else "round({})")

    def __eq__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "==", other)

    def __ne__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "!=", other)

    def __gt__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, ">", other)

    def __ge__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, ">=", other)

    def __lt__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "<", other)

    def __le__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "<=", other)

    def __or__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "|", other)

    def __and__(self, other: AudioArg):
        from .op import Op2Node
        return Op2Node(self, "&", other)
