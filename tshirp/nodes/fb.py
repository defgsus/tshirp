from .base import *


class Feedback(AudioNode):
    input: Parameter

    def __init__(
            self,
            input: AudioNode|None = None
    ):
        super().__init__()
        self.input: AudioNode|None = input

    def __call__(self): # pragma nocover
        if self.input is None:
            self.output = 0.
        else:
            self.output = self.input
