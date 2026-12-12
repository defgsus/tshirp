from .base import *


class OnOff(AudioNode):
    """
    Flip between 0 and 1 on every sample
    """

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"onoff_value_{self.id}": 0,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        value = f"onoff_value_{self.id}"
        return f"""
{value} = 1 - {value}
{self.output_name} = {value}
""".strip()


class Count(AudioNode):
    """
    Count up on each trigger.
    """
    def __init__(
            self,
            start: int | AudioNode = 0,
            trigger: AudioNode | None = None,
    ):
        super().__init__()
        if isinstance(start, (int, AudioNode)):
            pass
        else:
            raise TypeError(f"Expected `start` to be int or AudioNode, got {type(start).__name__}")
        self.start = start
        self.trigger = trigger or self._current_trigger()
        if self.trigger is None:
            raise ValueError(f"trigger must not be None")

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"count_value_{self.id}": self.start if isinstance(self.start, int) else 0,
            f"count_started_{self.id}": 0,
            f"count_triggered_{self.id}": 0,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        value = f"count_value_{self.id}"
        started = f"count_started_{self.id}"
        triggered = f"count_triggered_{self.id}"

        lines = []
        trigger = get_value(self.trigger, lookup, lines)

        if isinstance(self.start, AudioNode):
            start = get_value(self.start, lookup, lines)
            lines.append(f"""
if not {started}:
    {started} = 1
    {value} = {start}
""".strip())

        lines.append(f"""
if {triggered} == 0 and {trigger} > 0.:
    {triggered} = 1
    {value} += 1
elif {triggered} != 0 and {trigger} <= 0.:
    {triggered} = 0
{self.output_name} = {value}
""".strip())
        return "\n".join(lines)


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

