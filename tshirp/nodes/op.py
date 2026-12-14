from .base import AudioNode, get_value


class Op1Node(AudioNode):

    def __init__(self, a, op: str):
        super().__init__()
        self.a = a
        self.op = op

    def __repr__(self):
        return self.op.format(repr(self.a))

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        var_a = get_value(self.a, lookup, lines)
        lines.append(f"{self.output_name} = {self.op.format(var_a)}")
        return "\n".join(lines)


class Op2Node(AudioNode):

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
        if self.op in ("|", "&"):
            eq = f"np.int64({var_a}) {self.op} np.int64({var_b})"
        else:
            eq = f"{var_a} {self.op} {var_b}"
        if self.op in (">", ">=", "<", "<=", "==", "|", "&"):
            eq = f"np.float32({eq})"
        lines.append(f"{self.output_name} = {eq}")
        return "\n".join(lines)
