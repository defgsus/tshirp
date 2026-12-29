import warnings
from typing import Literal

from .base import *
from ..functions import Interpolation, InterpolationType#


def check_seed(seed: int | AudioNode):
    if isinstance(seed, int):
        if seed == 0:
            warnings.warn(f"A zero seed won't make any values")
    elif isinstance(seed, AudioNode):
        pass
    else:
        raise TypeError(f"Expected seed to be int or AudioNode, got {type(seed).__name__}")


class Random(AudioNode):
    """
    Generates random numbers in the range [0, 1] whenever triggered.
    """
    trigger: Parameter
    seed: Parameter
    state: State
    value: State
    triggered: State

    def __init__(
            self,
            trigger: AudioNode | None = None,
            seed: int | AudioNode = 23,
    ):
        """
        Generates random numbers in the range [0, 1] whenever triggered.

        :param trigger: optional AudioNode, automatically assigned when inside `with NoteOn():` block
        :param seed: either and int value or an AudioNode.
            In case of an AudioNode, the seed is assigned during the first generated sample
        """
        super().__init__()
        check_seed(seed)
        self.trigger = trigger or self._current_trigger()
        self.seed = seed
        self.state = self.seed if isinstance(self.seed, int) else 0
        self.value = 0.
        self.triggered = 0

    def __call__(self): # pragma nocover
        if self.triggered == 0 and self.trigger > 0.:
            self.triggered = 1
            if self.state == 0:
                self.state = np.int64(self.seed)
            self.state ^= self.state >> np.uint64(12)
            self.state ^= self.state << np.uint64(25)
            self.state ^= self.state >> np.uint64(27)
            r = self.state * np.uint64(2685821657736338717)
            self.value = (r >> np.uint64(11)) * (1.0 / 9007199254740992.0) + .5
        elif self.triggered != 0 and self.trigger <= 0.:
            self.triggered = 0
        self.output = self.value


class RandomAt(Random):
    """
    Generates random numbers in the range [0, 1] whenever triggered, then returns to zero
    """
    def __init__(
            self,
            trigger: AudioNode | None = None,
            seed: int | AudioNode = 23,
    ):
        """
        Generates random numbers in the range [0, 1] whenever triggered, then returns to zero.

        :param trigger: optional AudioNode, automatically assigned when inside `with NoteOn():` block
        :param seed: either and int value or an AudioNode.
            In case of an AudioNode, the seed is assigned during the first generated sample
        """
        super().__init__(trigger, seed)

    def __call__(self): # pragma nocover
        if self.triggered == 0 and self.trigger > 0.:
            self.triggered = 1
            if self.state == 0:
                self.state = np.int64(self.seed)
            self.state ^= self.state >> np.uint64(12)
            self.state ^= self.state << np.uint64(25)
            self.state ^= self.state >> np.uint64(27)
            r = self.state * np.uint64(2685821657736338717)
            self.value = (r >> np.uint64(11)) * (1.0 / 9007199254740992.0) + .5
        else:
            if self.triggered != 0 and self.trigger <= 0.:
                self.triggered = 0
            self.value = 0.
        self.output = self.value


class Noise(AudioNode):
    seed: Parameter
    state: State

    def __init__(
            self,
            seed: int | AudioNode = 23,
    ):
        """
        Generates random numbers in the range [0, 1] every second.

        :param seed: either and int value or an AudioNode.
            In case of an AudioNode, the seed is assigned during the first generated sample
        """
        super().__init__()
        check_seed(seed)
        self.seed = seed
        self.state = self.seed if isinstance(self.seed, int) else 0

    def __call__(self): # pragma nocover
        if self.state == 0:
            self.state = np.int64(self.seed)
        self.state ^= self.state >> np.uint64(12)
        self.state ^= self.state << np.uint64(25)
        self.state ^= self.state >> np.uint64(27)
        r = self.state * np.uint64(2685821657736338717)
        self.output = (r >> np.uint64(11)) * (2.0 / 9007199254740992.0)


class SmoothNoise(AudioNode):
    freq: Parameter
    seed: Parameter
    slope: Parameter

    state: State
    phase: State
    a: State
    b: State

    def __init__(
            self,
            freq: AudioArg,
            seed: int | AudioNode = 23,
            interpolation: InterpolationType = "quintic",
            slopes: bool = False,
    ):
        """
        :param freq: float or AudioNode, the frequency in hz of the noise control points
        :param seed: either and int value or an AudioNode.
            In case of an AudioNode, the seed is assigned during the first generated sample
        :param interpolation: str, type of interpolation between control points
        :param slopes: bool, whether to interpolate between values or slopes at control points
        """
        super().__init__()
        check_seed(seed)
        self.freq = freq
        self.seed = seed
        self.interpolation = Interpolation(interpolation)
        self.slopes = slopes
        if self.slopes and interpolation == "step":
            warnings.warn(f"interpolation='step' and slopes=True does not really work in {self}")
        self.slope = int(self.slopes)
        self.state = self.seed if isinstance(self.seed, int) else 0
        self.phase = 1.
        self.a = 0.
        self.b = 0.

    def __call__(self): # pragma nocover
        t = self.phase
        f = self.interpolation(t)

        if self.slope:
            self.output = 2. * ((1. - f) * (self.a * t) + f * self.b * (t - 1.))
        else:
            self.output = self.a + (self.b - self.a) * f

        self.phase += max(0., self.freq) / self.sample_rate
        while self.phase >= 1.0:
            self.phase -= 1.0
            self.a = self.b
            if self.state == 0:
                self.state = np.int64(self.seed)
            self.state ^= self.state >> np.uint64(12)
            self.state ^= self.state << np.uint64(25)
            self.state ^= self.state >> np.uint64(27)
            r = self.state * np.uint64(2685821657736338717)
            self.b = (r >> np.uint64(11)) * (2.0 / 9007199254740992.0)

