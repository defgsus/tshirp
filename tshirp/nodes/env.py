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
        trigger = trigger or self._current_trigger()
        self.trigger = trigger or 1.
        self.value = 0. if trigger else 1.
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
    last_output: State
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
        self.triggered = 0
        self.state = 2 if trigger else 0
        self.value = 0.
        self.last_output = 0.

    def __call__(self):
        if self.triggered == 0 and self.trigger > 0.:
            if self.state == 0:
                self.value = 1. - (1. - self.last_output) ** (1. / self.exp)
            else:
                self.value = self.last_output ** self.exp

            self.triggered = 1  # store triggered
            self.state = 0  # start attack
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0

        if self.state == 0:  # attack
            self.value += (1. / max(0.0001, self.attack)) / self.sample_rate
            if self.value > 0.999:
                self.value = 1.
                self.state = 1
            self.output = 1. - (1. - self.value) ** self.exp
            #self.output = self.value ** (1 / self.exp)

        elif self.state == 1:  # decay
            self.output = self.value ** self.exp
            self.value -= (1. / max(0.0001, self.decay)) / self.sample_rate
            if self.value < 0.0001:
                self.value = 0.
                self.state = 2  # off
        else:
            self.output = 0.

        self.last_output = self.output

AD = AttackDecay
