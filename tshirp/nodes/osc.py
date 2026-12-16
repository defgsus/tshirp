from .base import *


class Sin(AudioNode):
    freq: Parameter
    phase: State

    def __init__(
            self,
            freq: AudioArg,
            phase: AudioArg = 0.,
    ):
        super().__init__()
        self.freq = freq
        self.phase = phase

    def __call__(self):
        self.phase += self.freq / self.sample_rate
        if self.phase > 1.:
            self.phase -= 1.
        elif self.phase < -1.:
            self.phase += 1.
        self.output = np.sin(self.phase * 2. * np.pi)


class Pulse(AudioNode):
    freq: Parameter
    width: Parameter
    phase: State

    def __init__(
            self,
            freq: AudioArg,
            phase: AudioArg = 0.,
            width: AudioArg = 0.01,
    ):
        super().__init__()
        self.freq = freq
        self.phase = phase
        self.width = width

    def __call__(self):
        self.phase += self.freq / self.sample_rate
        if self.phase > 1.:
            self.phase -= 1.
        elif self.phase < -1.:
            self.phase += 1.
        self.output = 1. if self.phase <= self.width else 0.

