
from .base import *


class Delay(AudioNode):
    def __init__(
            self,
            input: AudioNode,
            seconds: AudioArg = .1,
            feedback: AudioArg = 0.,
            buffer_size: int = 65536,
    ):
        super().__init__()
        self.input = input
        self.seconds = seconds
        self.feedback = feedback
        self.buffer_size = buffer_size

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"delay_pos_{self.id}": 0,
            f"delay_buffer_{self.id}": [self.buffer_size],
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        pos = f"delay_pos_{self.id}"
        buffer = f"delay_buffer_{self.id}"

        lines = []
        input = get_value(self.input, lookup, lines)
        seconds = get_value(self.seconds, lookup, lines)
        feedback = get_value(self.feedback, lookup, lines)
        lines.append(f"""
read_pos_f = {pos} - {seconds} * sample_rate
read_pos = int(read_pos_f)
f = read_pos_f - read_pos
b1 = {buffer}[read_pos % {self.buffer_size}]
b2 = {buffer}[(read_pos + 1) % {self.buffer_size}]
{self.output_name} = b1 + f * (b2 - b1)
{buffer}[{pos}] = {input} + {feedback} * {self.output_name}
{pos} = ({pos} + 1) % {self.buffer_size}
""".strip())
        return "\n".join(lines)

