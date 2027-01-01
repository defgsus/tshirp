from typing import Iterable

from .base import *
from ..functions import Interpolation, InterpolationType, InterpolationTypeNoStep


class NoteOn(AudioNode):

    def __init__(
            self,
    ):
        super().__init__()

    def __call__(self): # pragma nocover
        self.output = self.notes[self.channel, self.frame, 0]

    def __enter__(self):
        self._push_trigger(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._pop_trigger()



class NoteVar(AudioNode):
    """
    An arbitrary value attached to a note_on call.

        env = Decay(NoteVar("decay"), trigger=NoteOn())
        ...
        engine.note_on(23, freq=64, decay=.3)
    """
    _index: Constant
    value: State

    def __init__(
            self,
            name: str,
            default: float | int | None = None
    ):
        """
        Create a NoteVar() instance for given `name`.

        :param name: str, identifies the variable. Would be used later in AudioEngine.note_on(..., name=)
        :param default: optional float (or int) default value.
            Without a default and no value specified in `AudioEngine.note_on`,
            a voice keeps its previous value, which is initially zero.
            With multiple channels, this value depends on voice allocation and might change for the
            same sequences of notes but different number of channels.

            Also note that a default binds to the NodeVar's name not to the AudioNode. E.g. for
                NodeVar("x") + NodeVar("x", default=.3)
            both nodes have a default of .3 now. The following raises a CompileError:
                NodeVar("x", default=.2) + NodeVar("x", default=.3)
        """
        super().__init__()
        self.name = name
        # index is set later by compiler
        self._index = 1
        self.value = 0.
        self.default = default

    def __call__(self): # pragma nocover
        if self.notes[self.channel, self.frame, 0] > 0.:
            self.value = self.notes[self.channel, self.frame, self._index]
        self.output = self.value


class NoteFreq(NoteVar):

    def __init__(self):
        super().__init__("freq")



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
            interpolation: InterpolationTypeNoStep = "linear",
    ):
        super().__init__()
        if interpolation == "step":
            raise ValueError("Step interpolation not supported by Control node")
        self.name = name
        self.interpolation = Interpolation(interpolation)
        self.index = 0  # assigned by compiler.get_kernel_code()
        self.t = 0.
        self.value = 0.
        self.value_a = 0.
        self.value_b = 0.
        self.step_size = 0.

    def __call__(self): # pragma nocover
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


class Sequence(AudioNode):
    sequence: Constant
    freq: Parameter
    loop: Parameter
    trigger: Parameter
    phase: State
    triggered: State

    def __init__(
            self,
            sequence: Iterable[int | float],
            freq: AudioArg | None = None,
            length: AudioArg | None = None,
            interpolation: InterpolationType = "step",
            loop: bool = False,
            trigger: AudioNode | None = None,
    ):
        if (freq is None and length is None) or (
                freq is not None and length is not None
        ):
            raise ValueError("Need to specify one of 'freq' or 'length'")
        super().__init__()
        self.sequence = np.array(sequence, dtype=np.float32)
        if length is None:
            self.freq = freq
        else:
            self.freq = 1. / length
        self.loop = int(loop)
        self.phase = 0.
        self.interpolation = Interpolation(interpolation)
        trigger = trigger or self._current_trigger()
        self.trigger = trigger or 0.
        self.triggered = 1 if not trigger else 0

    def __call__(self): # pragma nocover
        if self.triggered == 0 and self.trigger > 0.:
            self.triggered = 1
            self.phase = 0.
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0

        self.phase = max(0., self.phase + self.freq / self.sample_rate)

        if self.loop:
            seq_pos_f = (self.phase % 1.) * self.sequence.shape[0]
            seq_pos = np.int64(seq_pos_f)
            t = seq_pos_f - seq_pos
        else:
            seq_pos_f = self.phase * (self.sequence.shape[0] - 1)
            if seq_pos_f < self.sequence.shape[0] - 1:
                seq_pos = np.int64(seq_pos_f)
                t = seq_pos_f - seq_pos
            else:
                seq_pos = self.sequence.shape[0] - 1
                t = 0.

        t = self.interpolation(t)

        self.output = self.sequence[seq_pos] * (1. - t) + t * self.sequence[(seq_pos + 1) % self.sequence.shape[0]]
