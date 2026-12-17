from .base import *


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
