from .base import *


class Clamp(AudioNode):
    input: Parameter
    min: Parameter
    max: Parameter

    def __init__(self, input: AudioNode, min: AudioArg, max: AudioArg):
        super().__init__()
        self.input = input
        self.min = min
        self.max = max

    def __call__(self): # pragma nocover
        self.output = min(self.max, max(self.min, self.input))


class ClampMin(AudioNode):
    input: Parameter
    min: Parameter

    def __init__(self, input: AudioNode, min: AudioArg):
        super().__init__()
        self.input = input
        self.min = min

    def __call__(self): # pragma nocover
        self.output = max(self.input, self.min)


class ClampMax(AudioNode):
    input: Parameter
    max: Parameter

    def __init__(self, input: AudioNode, max: AudioArg):
        super().__init__()
        self.input = input
        self.max = max

    def __call__(self): # pragma nocover
        self.output = min(self.input, self.max)
