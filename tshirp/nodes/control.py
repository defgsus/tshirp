from .base import *
from ..functions import Interpolation, InterpolationType


class NoteOn(AudioNode):

    def __init__(
            self,
    ):
        super().__init__()

    def __call__(self):
        self.output = self.notes[self.channel, self.frame, 0]

    def __enter__(self):
        self._push_trigger(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._pop_trigger()


class NoteFreq(AudioNode):
    value: State

    def __init__(
            self,
    ):
        super().__init__()
        self.value = 0.

    def __call__(self):
        if self.notes[self.channel, self.frame, 0] > 0.:
            self.value = self.notes[self.channel, self.frame, 1]
        self.output = self.value


class Control(AudioNode):
    index: Parameter
    t: State
    value: State
    value_a: State
    value_b: State
    step_size: State

    def __init__(
            self,
            name: str,
            interpolation: InterpolationType = "linear",
    ):
        super().__init__()
        self.name = name
        self.interpolation = Interpolation(interpolation)
        self.index = 0  # assigned by compiler.get_kernel_code()
        self.t = 0.
        self.value = 0.
        self.value_a = 0.
        self.value_b = 0.
        self.step_size = 0.

    def __call__(self):
        i = np.int64(self.index) * 3
        on = self.controls[self.channel, self.frame, i]
        if on:
            value = self.controls[self.channel, self.frame, i + 1]
            step_size = self.controls[self.channel, self.frame, i + 2]
            self.value_a = self.value
            self.value_b = value
            self.step_size = step_size
            self.t = 0.

        if self.step_size > 0.:
            self.t += self.step_size
            if self.t >= 1.:
                self.t = 1.
                self.step_size = 0.
            t = self.interpolation(self.t)
            self.value = self.value_a * (1. - t) + t * self.value_b

        self.output = self.value
