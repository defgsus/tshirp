from .base import *


class Decay(AudioNode):

    def __init__(self, decay: AudioArg, trigger: AudioNode | None = None):
        super().__init__()
        self.decay = decay
        self.trigger = trigger

    def state_vars(self) -> dict[str, VariableType]:
        vars = {
            f"decay_{self.id}": 1.,
        }
        if self.trigger is not None:
            vars.update({
                f"decay_state_{self.id}": 0,
            })
        return vars

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        decay_value = get_value(self.decay, lookup, lines)
        trigger_value = get_value(self.trigger, lookup, lines)
        state_name = f"decay_{self.id}"
        state_state_name = f"decay_state_{self.id}"
        floor = "0.0001"

        if trigger_value:
            lines.append(f"""
if {state_state_name} == 0 and {trigger_value} > 0.:
    {state_name} = 1.
    {state_state_name} = 1
elif {state_state_name} == 1 and {trigger_value} <= 0.:
    {state_state_name} = 0        
""".strip())

        lines.append(f"""
{self.output_name} = {state_name}
{state_name} *= {floor} ** (1. / ({decay_value} * sample_rate))
if {state_name} < {floor}:
    {state_name} = 0.
    {state_state_name} = 0
""".strip())
        return "\n".join(lines)


class AttackDecay(AudioNode):

    def __init__(self, attack: AudioArg, decay: AudioArg, trigger: AudioNode | None = None):
        super().__init__()
        self.attack = attack
        self.decay = decay
        self.trigger = trigger

    def state_vars(self) -> dict[str, VariableType]:
        vars = {
            f"attack_decay_{self.id}": 1. if self.trigger is None else 0.,
            f"attack_decay_state_{self.id}": 0 if self.trigger is None else 2,
        }
        if self.trigger is not None:
            vars.update({
                f"attack_decay_triggered_{self.id}": 0,
            })
        return vars

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        attack_value = get_value(self.attack, lookup, lines)
        decay_value = get_value(self.decay, lookup, lines)
        trigger_value = get_value(self.trigger, lookup, lines)
        state_name = f"attack_decay_{self.id}"
        state_state_name = f"attack_decay_state_{self.id}"
        state_triggered_name = f"attack_decay_triggered_{self.id}"
        floor = "0.0001"

        if trigger_value:
            lines.append(f"""
if {state_triggered_name} == 0 and {trigger_value} > 0.:
    {state_triggered_name} = 1  # store triggered
    if {state_state_name} != 0:
        {state_name} = 1. - {state_name}  # from current level
    {state_state_name} = 0      # start attack
elif {state_triggered_name} == 1 and {trigger_value} <= 0.:
    {state_triggered_name} = 0        
""".strip())

        lines.append(f"""
if {state_state_name} == 0:  # attack
    {state_name} *= {floor} ** (1. / ({attack_value} * sample_rate))
    {self.output_name} = 1. - {state_name}
    if {state_name} < {floor}:
        {state_name} = 1.
        {state_state_name} = 1
elif {state_state_name} == 1:  # decay
    {self.output_name} = {state_name}
    {state_name} *= {floor} ** (1. / ({decay_value} * sample_rate))
    if {state_name} < {floor}:
        {state_name} = 0.
        {state_state_name} = 2  # off
else:
    {self.output_name} = 0.
""".strip())
        return "\n".join(lines)
