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

    def __call__(self):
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


class Harmonics(WavetableBase):

    def __init__(
            self,
            harmonics: Iterable[float],
            freq: AudioArg,
            phase: AudioArg = 0.,
            phases: Iterable[float] | None = None,
            size: int = 4096,
    ):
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



class HarmonicSquare(Harmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., n: int = 50, size: int = 4096):
        t = np.arange(n)
        t = 1 / (1+t)
        t[1::2] = 0
        super().__init__(harmonics=t, freq=freq, phase=phase, size=size)


class HarmonicSaw(Harmonics):
    def __init__(self, freq: AudioArg, phase: AudioArg = 0., n: int = 50, size: int = 4096):
        t = np.arange(n)
        t = 1 / (1+t)
        super().__init__(harmonics=-t, freq=freq, phase=phase, size=size)
