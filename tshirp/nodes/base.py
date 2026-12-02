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

    def __repr__(self):
        args = ", ".join(
            f"{key}={repr(value)}"
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        )
        return f"{self.__class__.__name__}({args})"

    def state_vars(self) -> dict[str, VariableType]:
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
        for key, value in self.__dict__.items():
            if not key.startswith("_"):
                if isinstance(value, AudioNode):
                    if value not in ret:
                        ret.append(value)
                if isinstance(value, (list, tuple)):
                    for v in value:
                        if isinstance(v, AudioNode) and v not in ret:
                            ret.append(v)
        return ret

    def __add__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "+", other)

    def __radd__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "+", self)

    def __mul__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(self, "*", other)

    def __rmul__(self, other: AudioArg):
        from .op import OperatorNode
        return OperatorNode(other, "*", self)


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
