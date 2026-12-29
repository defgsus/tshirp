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

