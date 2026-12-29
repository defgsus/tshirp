from .base import *


class OnOff(AudioNode):
    """
    Flip between 0 and 1 on every sample
    """
    value: State

    def __init__(self):
        super().__init__()
        self.value = 0.

    def __call__(self): # pragma nocover
        self.value = 1. - self.value
        self.output = self.value


class Count(AudioNode):
    """
    Count up on each trigger.
    """
    start: Parameter
    trigger: Parameter
    value: State
    started: State
    triggered: State

    def __init__(
            self,
            start: int | AudioNode = 0,
            trigger: AudioNode | None = None,
    ):
        super().__init__()
        if not isinstance(start, (int, AudioNode)):
            raise TypeError(f"Expected `start` to be int or AudioNode, got {type(start).__name__}")
        self.start = start
        self.trigger = trigger or self._current_trigger()
        if self.trigger is None:
            raise ValueError(f"trigger is required")
        self.value = self.start if isinstance(self.start, int) else 0
        self.started = 0
        self.triggered = 0

    def __call__(self): # pragma nocover
        if not self.started:
            self.started = 1
            self.value = self.start
        if self.triggered == 0 and self.trigger > 0.:
            self.triggered = 1
            self.value += 1
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0
        self.output = self.value


class SampleAndHold(AudioNode):
    """
    Sample and hold input value on trigger.
    """
    input: Parameter
    trigger: Parameter
    value: State
    triggered: State

    def __init__(self, input: AudioNode, trigger: AudioNode | None = None):
        super().__init__()
        self.input = input
        self.trigger = trigger or self._current_trigger()
        if self.trigger is None:
            raise ValueError(f"trigger is required")
        self.value = 0.
        self.triggered = 0

    def __call__(self): # pragma nocover
        if self.triggered == 0 and self.trigger > 0.:
            self.triggered = 1
            self.value = self.input
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0
        self.output = self.value
