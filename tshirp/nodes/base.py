import ast
import inspect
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
class ConstantVar(Any):
    pass
class Parameter(Any):
    pass
class State(Any):
    pass


static_id_counter: int = 0


class AudioNode:
    sample_rate: Global
    channel: Global
    frame: Global
    num_channels: Global
    num_frames: Global
    notes: Global
    controls: Global
    current_sample: Global
    current_second: Global

    _trigger_stack: list["AudioNode"] = []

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
        self.output: float = 0.
        self._extra_output_state_vars: set[str] = set()

    @classmethod
    def reset_ids(cls):
        global static_id_counter
        static_id_counter = 0

    def __repr__(self):
        return self._repr(set())

    def _repr(self, seen: "set[AudioNode]"):
        params = self._annotations(Parameter)
        args = ", ".join(
            f"{key}={_repr(value, seen)}"
            for key, value in self.__dict__.items()
            if not key.startswith("_")
                and key in params
        )
        return f"{self.__class__.__name__}({args})"

    def __call__(self):
        """
        Override to implement the functionality for this node.
        - Read parameters, constants, states with `self.<name>`
        - Overwrite states with `self.<state> = x`
        - Write result to `self.output`
        """
        raise NotImplementedError

    def _annotations(self, cls: Type) -> list[str]:
        ret = []
        for c in self.__class__.mro():
            annot = getattr(c, "__annotations__", {})
            for name, typ in annot.items():
                if isinstance(typ, type) and issubclass(typ, cls) and name not in ret:
                    ret.append(name)
        return ret

    def _ast_statements(self) -> list[ast.stmt]:
        """
        Override to create custom AST statements.
        Default is handled by tshirp/compiler.py
        """
        return []

    @property
    def output_name(self) -> str:
        return f"output_{self.id}"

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


def _repr(anything, seen: set):
    if isinstance(anything, AudioNode):
        if anything in seen:
            return "..."
        seen.add(anything)
        return anything._repr(seen)
    return repr(anything)