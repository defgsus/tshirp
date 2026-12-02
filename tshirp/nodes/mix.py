from .base import *


class Mix(AudioNode):

    def __init__(self, *nodes: AudioNode):
        super().__init__()
        self.nodes = nodes

    def __repr__(self):
        nodes = ", ".join(repr(n) for n in self.nodes)
        return f"{self.__class__.__name__}({nodes})"

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        values = []
        for node in self.nodes:
            values.append(get_value(node, lookup, lines))
        mix_stmt = " + ".join(values)
        lines.append(f"{self.output_name} = {mix_stmt}")
        return "\n".join(lines)
