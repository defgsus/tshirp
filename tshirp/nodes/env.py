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


class ADSR(AudioNode):
    attack: Parameter
    decay: Parameter
    sustain: Parameter
    release: Parameter
    exp: Parameter
    trigger: Parameter

    value: State
    stage: State
    triggered: State
    release_time: State

    IDLE: ConstantVar = 0
    ATTACK: ConstantVar = 1
    DECAY: ConstantVar = 2
    SUSTAIN: ConstantVar = 3
    RELEASE: ConstantVar = 4

    NOTE_ON: ConstantVar = 1
    NOTE_OFF: ConstantVar = 2

    def __init__(
            self,
            attack: AudioArg,
            decay: AudioArg,
            sustain: AudioArg,
            release: AudioArg,
            exp: AudioArg = 1.,
            trigger: AudioNode | None = None,
    ):
        super().__init__()
        self.attack = attack
        self.decay = decay
        self.sustain = sustain
        self.release = release
        self.exp = exp
        trigger = trigger or self._current_trigger()
        self.trigger = trigger or 1.
        self.triggered = 0
        self.stage = self.IDLE if trigger else self.ATTACK
        self.value = 0.
        self.release_time = 0.

    def __call__(self):
        event = 0
        if self.triggered in (0, 2) and self.trigger > 0.:
            event = self.NOTE_ON
            self.triggered = 1  # store trigger detected
            #print("X NOTE_ON ", self.current_second)
        elif self.triggered == 1 and self.trigger <= 0.:
            self.triggered = 2  # await one more note-off before propagation
            #print("X NOTE___ ", self.current_second)
        elif self.triggered == 2 and self.trigger <= 0.:
            event = self.NOTE_OFF
            self.triggered = 0  # await new trigger
            #print("X NOTE_OFF", self.current_second)

        if self.stage == self.ATTACK:
            self.value = min(self.value + 1.0 / max(self.attack * self.sample_rate, 1.0), 1.0)
            self.output = 1. - (1. - self.value) ** self.exp
            if self.value >= 1.0:
                self.stage = self.DECAY
            if event == self.NOTE_OFF:
                self.stage = self.RELEASE
                self.value = self.output ** (1. / self.exp)
                self.release_time = self.release
            elif event == self.NOTE_ON:
                self.stage = self.ATTACK
                self.value = 1. - (1. - self.output) ** (1. / self.exp)

        elif self.stage == self.DECAY:
            self.value = max(self.value - 1.0 / max(self.decay * self.sample_rate, 1.0), 0.0)
            self.output = self.sustain + (1.0 - self.sustain) * self.value ** self.exp
            if self.value <= 0.0:
                self.stage = self.SUSTAIN
            if event == self.NOTE_OFF:
                self.stage = self.RELEASE
                self.value = self.output ** (1. / self.exp)
                self.release_time = self.release
            elif event == self.NOTE_ON:
                self.stage = self.ATTACK
                self.value = 1. - (1. - self.output) ** (1. / self.exp)

        elif self.stage == self.SUSTAIN:
            self.value = 0.
            self.output = self.sustain
            if event == self.NOTE_OFF:
                self.stage = self.RELEASE
                self.value = self.output ** (1. / self.exp)
                self.release_time = self.release / self.value
            elif event == self.NOTE_ON:
                self.stage = self.ATTACK
                self.value = 1. - (1. - self.output) ** (1. / self.exp)

        elif self.stage == self.RELEASE:
            self.value = max(self.value - 1.0 / max(self.release_time * self.sample_rate, 1.0), 0.0)
            self.output = self.value ** self.exp
            if self.value <= 0.0:
                self.stage = self.IDLE
            if event == self.NOTE_ON:
                self.stage = self.ATTACK
                self.value = 1. - (1. - self.output) ** (1. / self.exp)

        else:
            self.value = 0.
            self.output = 0.
            if event == self.NOTE_ON:
                self.stage = self.ATTACK
