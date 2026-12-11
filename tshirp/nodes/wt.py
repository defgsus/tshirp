from typing import Iterable

from .base import *


class WavetableBase(AudioNode):

    def __init__(
            self,
            freq: AudioArg,
            phase: AudioArg = 0.,
            size: int = 4096,
    ):
        super().__init__()
        self.freq = freq
        self.phase = phase
        self.size = int(size)

    @property
    def table_name(self) -> str:
        return f"{self.__class__.__name__}_table_{self.id}"

    def state_vars(self) -> dict[str, VariableType]:
        return {f"wt_phase_{self.id}": 0.}

    def constant_vars(self) -> dict[str, Any]:
        return {self.table_name: self.create_table()}

    def create_table(self) -> AudioArray:
        raise NotImplementedError

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        phase = f"wt_phase_{self.id}"
        table = self.table_name
        lines = []
        freq = get_value(self.freq, lookup, lines)
        phase_mod = get_value(self.phase, lookup, lines)

        lines.append(f"""
{phase} += {freq} / sample_rate
if {phase} > 1.:
    {phase} -= 1.
p = ({phase} + {phase_mod}) * {self.size}
idx = int(p)
frac = p - idx 
t1 = {table}[idx % {self.size}]
t2 = {table}[(idx + 1) % {self.size}]
{self.output_name} = t1 + (t2 - t1) * frac
""".strip())
        return "\n".join(lines)


class Harmonics(WavetableBase):

    def __init__(
            self,
            harmonics: Iterable[float],
            freq: AudioArg,
            phase: AudioArg = 0.,
            phases: Iterable[float] | None = None,
            size: int = 4096,
    ):
        super().__init__(freq=freq, phase=phase, size=size)
        self.harmonics: list[float] = list(harmonics)
        if phases is None:
            phases = [0.] * len(self.harmonics)
        else:
            phases = list(phases)
            if len(phases) != len(self.harmonics):
                raise ValueError(f"Expected phases of length {len(self.harmonics)}, got {len(phases)}")
        self.phases: list[float] = phases

    def create_table(self) -> AudioArray:
        table = np.zeros(self.size, dtype=np.float64)
        x = np.arange(self.size) / self.size
        for freq, (amp, p) in enumerate(zip(self.harmonics, self.phases), start=1):
            if amp:
                table += amp * np.sin((x * freq + p) * np.pi * 2.)
        table /= np.abs(table).max()
        return table.astype(np.float32)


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
