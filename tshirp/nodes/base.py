from typing import Any

import numpy.typing as npt
import numpy as np


AudioArray = npt.NDArray[np.float32]

AudioArg = "int | float | AudioNode"

VariableType = float | int


static_id_counter: int = 0


class AudioNode:

    def __init__(self):
        global static_id_counter
        self.id = static_id_counter
        static_id_counter += 1
        self._extra_output_state_vars: set[str] = set()

    def __repr__(self):
        args = ", ".join(
            f"{key}={repr(value)}"
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        )
        return f"{self.__class__.__name__}({args})"

    def state_vars(self) -> dict[str, VariableType]:
        return {}

    def constant_vars(self) -> dict[str, Any]:
        return {}

    def output_vars(self) -> list[str]:
        return [f"out_{self.__class__.__name__.lower()}_{self.id}"]

    @property
    def output_name(self) -> str:
        return self.output_vars()[0]

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        raise NotImplementedError

    def parents(self) -> "list[AudioNode]":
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
        from ..compiler import get_node_code
        code, _, _ = get_node_code(self)
        return code

    def _add_output_state(self, name: str):
        """
        Store the output to this state variable as well.
        :param name: variable name
        """
        self._extra_output_state_vars.add(name)

    def __hash__(self):
        return id(self)

    def __add__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "+", other)

    def __radd__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "+", self)

    def __sub__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "-", other)

    def __rsub__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "-", self)

    def __mul__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "*", other)

    def __rmul__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "*", self)

    def __truediv__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "/", other)

    def __rtruediv__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "/", self)

    def __pow__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "**", other)

    def __rpow__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "**", self)

    def __eq__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "==", other)

    def __gt__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, ">", other)

    def __ge__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, ">=", other)

    def __lt__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "<", other)

    def __le__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "<=", other)


def get_value(value: "AudioArg | None", lookup: set[AudioNode], lines: list[str]):
    if value is None:
        return None
    if isinstance(value, AudioNode):
        ret_value = value.output_name
        if value not in lookup:
            lines.append(value.gen_code(lookup))
    else:
        ret_value = repr(value)
    return ret_value
