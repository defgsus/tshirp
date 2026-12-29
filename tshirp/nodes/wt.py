from typing import Iterable

from .base import *


class WavetableBase(AudioNode):
    freq: Parameter
    phase: Parameter
    phase_state: State
    table: Constant

    def __init__(
            self,
            table: np.ndarray,
            freq: AudioArg,
            phase: AudioArg = 0.,
    ):
        super().__init__()
        self.freq = freq
        self.phase = phase
        self.phase_state = 0.
        self.table = table

    def __call__(self): # pragma nocover
        self.phase_state += self.freq / self.sample_rate
        if self.phase_state > 1.:
            self.phase_state -= 1.
        elif self.phase_state < -1.:
            self.phase_state += 1.
        p = (self.phase_state + self.phase) * self.table.shape[0]
        idx = int(p)
        frac = p - idx
        t1 = self.table[idx % self.table.shape[0]]
        t2 = self.table[(idx + 1) % self.table.shape[0]]
        self.output = t1 + (t2 - t1) * frac


class WTHarmonics(WavetableBase):

    def __init__(
            self,
            harmonics: Iterable[float],
            freq: AudioArg,
            phase: AudioArg = 0.,
            phases: Iterable[float] | None = None,
            size: int = 4096,
    ):
        """
        Create a wavetable with harmonic frequency components.
        :param harmonics: iterable of float with amplitudes for 1st, 2nd, 3rd, ... harmonic
        :param freq: AudioArg, frequency of wavetable oscillator
        :param phase: AudioArg, phase modulation of wavetable oscillator
        :param phases: optional iterable of float with phases for each harmonic [0, 1]
        :param size: int, size of the generated wavetable
        """
        if phases is None:
            phases = [0.] * len(harmonics)
        else:
            phases = list(phases)
            if len(phases) != len(harmonics):
                raise ValueError(f"Expected phases of length {len(harmonics)}, got {len(phases)}")

        table = np.zeros(size, dtype=np.float64)
        x = np.arange(size) / size
        for f, (amp, p) in enumerate(zip(harmonics, phases), start=1):
            if amp:
                table += amp * np.sin((x * f + p) * np.pi * 2.)
        table /= np.abs(table).max()

        super().__init__(table=table, freq=freq, phase=phase)



class WTSquare(WTHarmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., n: int = 50, size: int = 4096):
        t = np.arange(n) + 1
        t = 1 / t
        t[1::2] = 0
        super().__init__(harmonics=t, freq=freq, phase=phase, size=size)


class WTSaw(WTHarmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., n: int = 50, size: int = 4096):
        t = np.arange(n) + 1
        t = -1 / t
        super().__init__(harmonics=t, freq=freq, phase=phase, size=size)


class WTTri(WTHarmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., n: int = 50, size: int = 4096):
        t = np.arange(n) + 1
        t = 1 / (t ** 2)
        t[1::2] = 0
        t[2::4] *= -1
        super().__init__(harmonics=t, freq=freq, phase=phase, size=size)


class WTPulse(WTHarmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., width: float = .5, n: int = 50, size: int = 4096):
        t = np.arange(n) + 1
        t = np.sin(np.pi * t * width) / t
        super().__init__(harmonics=t, freq=freq, phase=phase, phases=[.25] * n, size=size)


class WTSpike(WTHarmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., width: float = .5, n: int = 50, size: int = 4096):
        t = np.arange(n) + 1
        t = np.sin(np.pi * t * width) / t
        super().__init__(harmonics=t, freq=freq, phase=phase, phases=[.5] * n, size=size)
