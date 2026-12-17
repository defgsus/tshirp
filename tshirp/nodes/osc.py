from .base import *


class OscBase(AudioNode):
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
        self.calc_output()

    def calc_output(self):
        raise NotImplementedError


class Sin(OscBase):
    def calc_output(self):
        self.output = np.sin(self.phase * 2. * np.pi)


class Saw(OscBase):
    def calc_output(self):
        self.output = self.phase * 2. - 1.


class Tri(OscBase):
    def calc_output(self):
        self.output = (
            self.phase * 4. - 1.
            if self.phase <= .5 else
            1. - (self.phase - .5) * 4.
        )


class Square(OscBase):
    def calc_output(self):
        self.output = 1. if self.phase <= .5 else -1.


class Pulse(OscBase):
    width: Parameter

    def __init__(
            self,
            freq: AudioArg,
            phase: AudioArg = 0.,
            width: AudioArg = 0.01,
    ):
        super().__init__(freq, phase)
        self.width = width

    def calc_output(self):
        self.output = 1. if self.phase <= self.width else 0.

