from __future__ import annotations
import ast
import dataclasses
import inspect
from typing import Any, Type, get_type_hints

import numpy.typing as npt
import numpy as np

class Global(Any):
    pass
class Constant(Any):
    pass
class ConstantVar(Any):
    pass
class Parameter(Any):
    pass
class State(Any):
    pass
class Output(Any):
    pass

@dataclasses.dataclass(frozen=True)
class OutputRef:
    node: AudioNode
    name: str

    @property
    def id_name(self) -> str:
        from ..compiler import node_var_name
        return node_var_name(self.node, self.name)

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


type AudioArray = npt.NDArray[np.float32]
type AudioArg = int | float | AudioNode | OutputRef
type VariableType = float | int | tuple[int] | list[int]
type AudioNodeList = list[AudioNode]
type AudioNodeSet = set[AudioNode]



static_id_counter: int = 0


class AudioNode:
    """
    Base class for all audio nodes.
    """
    sample_rate: Global
    channel: Global
    frame: Global
    num_channels: Global
    num_frames: Global
    notes: Global
    controls: Global
    current_sample: Global
    current_second: Global
    output: Output

    _trigger_stack: AudioNodeList = []

    def __init__(self):
        global static_id_counter
        static_id_counter += 1
        self.id = static_id_counter
        self.sample_rate = 48000
        self.channel = 0
        self.frame = 0
        self.num_channels = 1
        self.num_frames = 1
        self.current_sample = 0
        self.current_seconds = 0.
        self.notes = [[[0, 0]] * self.num_frames] * self.num_channels
        self.controls = [[[0]] * self.num_frames] * self.num_channels
        # make all outputs accessible as instance attributes
        for out_name in self._annotations(Output):
            setattr(self, out_name, OutputRef(self, out_name))

    @classmethod
    def reset_ids(cls):
        global static_id_counter
        static_id_counter = 0

    def __repr__(self):
        return self._repr(set())

    def _repr(self, seen: AudioNodeSet):
        params = self._annotations(Parameter)
        args = ", ".join(
            f"{key}={_repr(value, seen)}"
            for key, value in self.__dict__.items()
            if not key.startswith("_")
                and key in params
        )
        return f"{self.__class__.__name__}({args})"

    def __call__(self): # pragma nocover
        """
        Override to implement the functionality for this node.
        - Read parameters, constants, states with `self.<name>`
        - Overwrite states with `self.<state> = x`
        - Write result to `self.output`
        """
        raise NotImplementedError

    def _ast_statements(self) -> list[ast.stmt]:
        """
        Override to create custom AST statements
        instead of providing code in __call__ method.
        """
        return []

    def _annotations(self, cls: Type) -> list[str]:
        ret = []
        annot = get_type_hints(self.__class__)
        for name, typ in annot.items():
            if inspect.isclass(typ) and issubclass(typ, cls) and name not in ret:
                ret.append(name)
        return ret

    @property
    def output_name(self) -> str:
        from ..compiler import node_var_name
        return node_var_name(self, "output")

    def parents(self) -> AudioNodeList:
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
                elif isinstance(value, OutputRef):
                    if value.node not in ret_set:
                        ret.append(value.node)
                        ret_set.add(value.node)
                elif isinstance(value, (list, tuple)):
                    for v in value:
                        if isinstance(v, AudioNode) and v not in ret_set:
                            ret.append(v)
                            ret_set.add(v)
        return ret

    @classmethod
    def _push_trigger(cls, node: AudioNode):
        cls._trigger_stack.append(node)

    @classmethod
    def _pop_trigger(cls):
        if cls._trigger_stack:
            cls._trigger_stack.pop()

    @classmethod
    def _current_trigger(cls) -> AudioNode | None:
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


def _repr(anything, seen: set):
    if isinstance(anything, AudioNode):
        if anything in seen:
            return "..."
        seen.add(anything)
        return anything._repr(seen)
    return repr(anything)
