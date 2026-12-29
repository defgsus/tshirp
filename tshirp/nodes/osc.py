from .base import *


class OscBase(AudioNode):
    freq: Parameter
    phase: Parameter
    phase_state: State

    def __init__(
            self,
            freq: AudioArg,
            phase: AudioArg = 0.,
    ):
        super().__init__()
        self.freq = freq
        self.phase = phase
        self.phase_state = 0.

    def __call__(self): # pragma nocover
        self.phase_state += self.freq / self.sample_rate
        if self.phase_state > 1.:
            self.phase_state -= 1.
        elif self.phase_state < -1.:
            self.phase_state += 1.
        phase = (self.phase_state + self.phase) % 1.
        self.calc_output()

    def calc_output(self): # pragma nocover
        raise NotImplementedError


class Sin(OscBase):
    def calc_output(self): # pragma nocover
        self.output = np.sin(phase * 2. * np.pi)


class Saw(OscBase):
    def calc_output(self): # pragma nocover
        self.output = phase * 2. - 1.


class Tri(OscBase):
    def calc_output(self): # pragma nocover
        self.output = (
            phase * 4. - 1.
            if phase <= .5 else
            1. - (phase - .5) * 4.
        )


class Square(OscBase):
    def calc_output(self): # pragma nocover
        self.output = 1. if phase <= .5 else -1.


class Pulse(AudioNode):
    """
    Pulse oscillator, output: [0, 1]

    `width` can be float|AudioNode for ratio or int for exact sample width
    """
    freq: Parameter
    width: Parameter
    samples: State
    samples_width: State
    value: State

    def __init__(
            self,
            freq: AudioArg,
            width: AudioArg = 1,
    ):
        super().__init__()
        self.freq = freq
        self.width = width
        self.samples = 0
        self.samples_width = 0
        self.value = 0.

    def __call__(self): # pragma nocover
        if self.samples == 0:
            self.value = 1.
            self.samples = np.int64(max(1., 1. / self.freq * self.sample_rate)) - 1
            if isinstance(self.width, (int, np.int64)):
                self.samples_width = self.samples - self.width
            else:
                self.samples_width = self.samples - np.int64(self.samples * self.width)
        else:
            self.samples -= 1
            if self.samples <= self.samples_width:
                self.value = 0.

        self.output = self.value
