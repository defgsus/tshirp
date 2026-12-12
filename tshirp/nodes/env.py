from typing import Literal

from .base import *


class Decay(AudioNode):

    def __init__(
            self,
            decay: AudioArg,
            exp: AudioArg = 1.,
            trigger: AudioNode | None = None,
    ):
        super().__init__()
        self.decay = decay
        self.exp = exp
        self.trigger = trigger or self._current_trigger()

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
        decay = get_value(self.decay, lookup, lines)
        exp = get_value(self.exp, lookup, lines)
        trigger = get_value(self.trigger, lookup, lines)
        state_value = f"decay_{self.id}"
        state_state = f"decay_state_{self.id}"
        floor = "0.0001"

        if trigger:
            lines.append(f"""
if {state_state} == 0 and {trigger} > 0.:
    {state_value} = 1.
    {state_state} = 1
elif {state_state} == 1 and {trigger} <= 0.:
    {state_state} = 0        
""".strip())

        lines.append(f"""
{self.output_name} = {state_value} ** {exp}
{state_value} -= (1./max(0.0001, {decay})) / sample_rate
if {state_value} < {floor}:
    {state_value} = 0.
    {state_state} = 0
""".strip())
        return "\n".join(lines)


class AttackDecay(AudioNode):

    def __init__(
            self,
            attack: AudioArg,
            decay: AudioArg,
            exp: AudioArg = 1.,
            trigger: AudioNode | None = None,
    ):
        super().__init__()
        self.attack = attack
        self.decay = decay
        self.exp = exp
        self.trigger = trigger or self._current_trigger()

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
        attack = get_value(self.attack, lookup, lines)
        decay = get_value(self.decay, lookup, lines)
        trigger = get_value(self.trigger, lookup, lines)
        exp = get_value(self.exp, lookup, lines)
        state_value = f"attack_decay_{self.id}"
        state_state = f"attack_decay_state_{self.id}"
        state_triggered = f"attack_decay_triggered_{self.id}"
        floor = "0.0001"

        if trigger:
            lines.append(f"""
if {state_triggered} == 0 and {trigger} > 0.:
    {state_triggered} = 1  # store triggered
    if {state_state} != 0:
        {state_value} = 1. - {state_value}  # from current level
    {state_state} = 0      # start attack
elif {state_triggered} == 1 and {trigger} <= 0.:
    {state_triggered} = 0        
""".strip())

        lines.append(f"""
if {state_state} == 0:  # attack
    {state_value} -= (1./max(0.0001, {attack})) / sample_rate
    {self.output_name} = 1. - {state_value} ** {exp}
    if {state_value} < {floor}:
        {state_value} = 1.
        {state_state} = 1
elif {state_state} == 1:  # decay
    {self.output_name} = {state_value} ** {exp}
    {state_value} -= (1./max(0.0001, {decay})) / sample_rate
    if {state_value} < {floor}:
        {state_value} = 0.
        {state_state} = 2  # off
else:
    {self.output_name} = 0.
""".strip())
        return "\n".join(lines)

AD = AttackDecay