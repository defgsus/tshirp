from typing import Literal

from .base import *


class Decay(AudioNode):
    decay: Parameter
    exp: Parameter
    trigger: Parameter
    value: State
    triggered: State

    def __init__(
            self,
            decay: AudioArg,
            exp: AudioArg = 1.,
            trigger: AudioNode | None = None,
    ):
        super().__init__()
        self.decay = decay
        self.exp = exp
        self.trigger = trigger or self._current_trigger() or 1.
        self.value = 1.
        self.triggered = 0

    def __call__(self):
        if self.triggered == 0 and self.trigger > 0.:
            self.value = 1.
            self.triggered = 1
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0

        self.output = self.value ** self.exp
        self.value -= (1. / max(0.0001, self.decay)) / self.sample_rate
        if self.value < 0.0001:
            self.value = 0.


class AttackDecay(AudioNode):
    attack: Parameter
    decay: Parameter
    exp: Parameter
    trigger: Parameter
    value: State
    state: State
    triggered: State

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
        trigger = trigger or self._current_trigger()
        self.trigger = trigger or 1.
        self.triggered = 0 if trigger is None else 2
        self.state = 0
        self.value = 0.

    def __call__(self):
        if self.triggered == 0 and self.trigger > 0.:
            self.triggered = 1  # store triggered
            if self.state != 0:
                self.value = 1. - self.value  # from current level
            self.state = 0  # start attack
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0

        if self.state == 0:  # attack
            self.value -= (1. / max(0.0001, self.attack)) / self.sample_rate
            self.output = 1. - self.state ** self.exp
            if self.value < 0.0001:
                self.value = 1.
                self.state = 1

        elif self.state == 1:  # decay
            self.output = self.value ** self.exp
            self.value -= (1. / max(0.0001, self.decay)) / self.sample_rate
            if self.value < 0.0001:
                self.value = 0.
                self.state = 2  # off
        else:
            self.output = 0.

AD = AttackDecay
