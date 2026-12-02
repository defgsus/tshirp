from .base import AudioNode, get_value


class OperatorNode(AudioNode):

    def __init__(self, a, op: str, b):
        super().__init__()
        self.a = a
        self.op = op
        self.b = b

    def __repr__(self):
        return f"{repr(self.a)} {self.op} {repr(self.b)}"

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        var_a = get_value(self.a, lookup, lines)
        var_b = get_value(self.b, lookup, lines)
        lines.append(f"{self.output_name} = {var_a} {self.op} {var_b}")
        return "\n".join(lines)
