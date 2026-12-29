from .base import *


class Mix(AudioNode):
    """
    Simply add all input nodes together
    """
    nodes: Parameter

    def __init__(self, *nodes: AudioNode):
        super().__init__()
        if not nodes:
            raise ValueError("Expecting at least one AudioNode")
        self.nodes = nodes

    def __repr__(self):
        nodes = ", ".join(repr(n) for n in self.nodes)
        return f"{self.__class__.__name__}({nodes})"

    def _ast_statements(self) -> list[ast.stmt]:
        values = []
        for node in self.nodes:
            values.append(node.output_name)
        mix_stmt = " + ".join(values)
        code = f"{self.output_name} = {mix_stmt}"
        return ast.parse(code).body


class MultiValueBase(AudioNode):
    values: Parameter

    def __init__(self, *values: AudioArg):
        super().__init__()
        if not values:
            raise ValueError("Expecting at least one value")
        self.values = values

    def __repr__(self):
        values = ", ".join(repr(v) for v in self.values)
        return f"{self.__class__.__name__}({values})"


class Min(MultiValueBase):
    """
    Return the minimum of all input nodes or values
    """
    def _ast_statements(self) -> list[ast.stmt]:
        values = []
        for value in self.values:
            if isinstance(value, AudioNode):
                value = value.output_name
            else:
                value = repr(value)
            values.append(value)
        values = ", ".join(values)
        code = f"{self.output_name} = {self.__class__.__name__.lower()}({values})"
        return ast.parse(code).body



class Max(Min):
    """
    Return the maximum of all input nodes or values
    """
    pass
