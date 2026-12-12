import warnings
from typing import Literal

from .base import *


class SampleAndHold(AudioNode):
    """
    Sample and hold input value on trigger.
    """
    def __init__(self, input: AudioNode, trigger: AudioNode | None = None):
        super().__init__()
        self.input = input
        self.trigger = trigger or self._current_trigger()

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"sh_value_{self.id}": 0.,
            f"sh_triggered_{self.id}": 0,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        value = f"sh_value_{self.id}"
        triggered = f"sh_triggered_{self.id}"

        lines = []
        input = get_value(self.input, lookup, lines)
        trigger = get_value(self.trigger, lookup, lines)
        lines.append(f"""
if {triggered} == 0 and {trigger} > 0.:
    {triggered} = 1
    {value} = {input}
elif {triggered} != 0 and {trigger} <= 0.:
    {triggered} = 0
{self.output_name} = {value}
""".strip())
        return "\n".join(lines)

