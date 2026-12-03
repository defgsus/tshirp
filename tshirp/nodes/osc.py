from typing import Literal

from .base import *


class Oscillator(AudioNode):

    def __init__(
            self,
            freq: AudioArg,
            phase: AudioArg = 0.,
            waveform: Literal["sin", "saw", "square"] = "sin",
    ):
        super().__init__()
        self.freq = freq
        self.phase = phase
        self.waveform = waveform

    def state_vars(self) -> dict[str, VariableType]:
        return {f"state_phase_{self.id}": 0.}

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        phase_name = f"state_phase_{self.id}"
        lines = []
        freq_value = get_value(self.freq, lookup, lines)
        phase_value = get_value(self.phase, lookup, lines)

        if self.waveform == "sin":
            func = f"np.sin(({phase_name} + {phase_value}) * np.pi * 2.)"
        elif self.waveform == "saw":
            func = f"{phase_name} * 2. - 1."
        elif self.waveform == "square":
            func = f"1. if {phase_name} > .5 else -1."
        else:
            raise ValueError(f"Invalid waveform '{self.waveform}'")

        lines.append(f"{phase_name} += {freq_value} / sample_rate")
        lines.append(f"if {phase_name} > 1.:")
        lines.append(f"    {phase_name} -= 1.")
        lines.append(f"{self.output_name} = {func}")
        return "\n".join(lines)


class Pulse(AudioNode):

    def __init__(
            self,
            freq: AudioArg,
            width: AudioArg = 0.01,
    ):
        super().__init__()
        self.freq = freq
        self.width = width

    def state_vars(self) -> dict[str, VariableType]:
        return {f"pulse_phase_{self.id}": 0.}

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        phase = f"pulse_phase_{self.id}"
        lines = []
        freq = get_value(self.freq, lookup, lines)
        width = get_value(self.width, lookup, lines)

        lines.append(f"{phase} += {freq} / sample_rate")
        lines.append(f"if {phase} > 1.:")
        lines.append(f"    {phase} -= 1.")
        lines.append(f"{self.output_name} = 1. if {phase} <= {width} else 0.")
        return "\n".join(lines)
