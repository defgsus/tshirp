
from .base import *


class Feedback(AudioNode):
    def __init__(
            self,
            input: AudioNode|None = None
    ):
        super().__init__()
        self.input: AudioNode|None = None
        if self.input:
            self.input._add_output_state(f"fb_value_{self.id}")

    def set_input(self, node: AudioNode):
        self.input = node
        self.input._add_output_state(f"fb_value_{self.id}")

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"fb_value_{self.id}": 0.,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        value = f"fb_value_{self.id}"

        lines = []
        lines.append(f"""
{self.output_name} = {value}
""".strip())
        return "\n".join(lines)

