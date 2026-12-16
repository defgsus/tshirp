from typing import Type

from .base import *


class FilterLP(AudioNode):
    input: Parameter
    freq: Parameter
    reso: Parameter
    
    ic1: State
    ic2: State
    
    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
    ):
        super().__init__()
        self.input = input
        self.freq = freq
        self.reso = reso
        self.ic1 = 0.
        self.ic2 = 0.
    
    def __call__(self):
        g = np.tan(np.pi * max(1., self.freq) / self.sample_rate)
        k = 2.0 - 2.0 * self.reso
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = self.input - self.ic2
        v1 = a1 * self.ic1 + a2 * v3
        v2 = self.ic2 + a2 * self.ic1 + a3 * v3
        self.ic1 = 2.0 * v1 - self.ic1
        self.ic2 = 2.0 * v2 - self.ic2
        self.output = v2


class FilterX(AudioNode):

    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            highpass: bool = False,
    ):
        super().__init__()
        self.input = input
        self.freq = freq
        self.reso = reso
        self.highpass = highpass

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"ic1_{self.id}": 0.,
            f"ic2_{self.id}": 0.,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        input_value = get_value(self.input, lookup, lines)
        freq_value = get_value(self.freq, lookup, lines)
        reso_value = get_value(self.reso, lookup, lines)
        id = self.id
        lines.append(f"""
g_{id} = np.tan(np.pi * max(1., {freq_value}) / sample_rate)
k_{id} = 2.0 - 2.0 * {reso_value}
a1_{id} = 1.0 / (1.0 + g_{id} * (g_{id} + k_{id}))
a2_{id} = g_{id} * a1_{id}
a3_{id} = g_{id} * a2_{id}
v3_{id} = {input_value} - ic2_{id}
v1_{id} = a1_{id} * ic1_{id} + a2_{id} * v3_{id}
v2_{id} = ic2_{id} + a2_{id} * ic1_{id} + a3_{id} * v3_{id}
ic1_{id} = 2.0 * v1_{id} - ic1_{id}
ic2_{id} = 2.0 * v2_{id} - ic2_{id}
""".strip())
        if self.highpass:
            lines.append(f"{self.output_name} = {input_value} - v2_{id}")
        else:
            lines.append(f"{self.output_name} = v2_{id}")
        return "\n".join(lines)


class Filter24(AudioNode):
    """
    24db/oct filter
    adapted from https://musicdsp.org/archive.php?classid=3#196 (azertopia@free.fr)
    """
    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            highpass: bool = False,
    ):
        super().__init__()
        self.input = input
        self.freq = freq
        self.reso = reso
        self.highpass = highpass

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"y1_{self.id}": 0.,
            f"y2_{self.id}": 0.,
            f"y3_{self.id}": 0.,
            f"y4_{self.id}": 0.,
            f"oldx_{self.id}": 0.,
            f"oldy1_{self.id}": 0.,
            f"oldy2_{self.id}": 0.,
            f"oldy3_{self.id}": 0.,
            f"oldy4_{self.id}": 0.,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = []
        input_value = get_value(self.input, lookup, lines)
        freq_value = get_value(self.freq, lookup, lines)
        reso_value = get_value(self.reso, lookup, lines)
        denorm = 0.0000001
        id = self.id
        lines.append(f"""
f_{id} = 2.0 * max(1., {freq_value}) / sample_rate
fc_{id} = f_{id} * (1.8 - 0.8 * f_{id})
fc2_{id} = 2.0 * fc_{id} - 1.0
t_{id} = (1.0 - fc_{id}) * 1.386249
t2_{id} = 12.0 + t_{id} * t_{id}
rc_{id} = {reso_value} * (t2_{id} + 6.0 * t_{id}) / (t2_{id} - 6.0 * t_{id})

x_{id} = {input_value} - rc_{id} * y4_{id}

y1_{id} = fc_{id} * x_{id}  + fc_{id} * oldx_{id}  - fc2_{id} * y1_{id}
y2_{id} = fc_{id} * y1_{id} + fc_{id} * oldy1_{id} - fc2_{id} * y2_{id}
y3_{id} = fc_{id} * y2_{id} + fc_{id} * oldy2_{id} - fc2_{id} * y3_{id}
y4_{id} = fc_{id} * y3_{id} + fc_{id} * oldy3_{id} - fc2_{id} * y4_{id}
y4_{id} = max(-1, min(1., y4_{id} - y4_{id} * y4_{id} * y4_{id} / 6. ))

oldx_{id} = x_{id}
oldy1_{id} = y1_{id} + {denorm}
oldy2_{id} = y2_{id} + {denorm}
oldy3_{id} = y3_{id} + {denorm}
oldy4_{id} = y4_{id}
""".strip())
        if self.highpass:
            lines.append(f"{self.output_name} = {input_value} - y4_{id} * 4.")
        else:
            lines.append(f"{self.output_name} = y4_{id} * 4.")
        return "\n".join(lines)


class BandpassBase(AudioNode):

    def __init__(
            self,
            filter_class: Type[AudioNode],
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            width: AudioArg = 0.,
    ):
        super().__init__()
        self.input = input
        self.freq = freq
        self.reso = reso
        self.width = width
        has_width = isinstance(width, AudioNode) or width != 0.
        self._filter_high = filter_class(
            input=self.input,
            freq=self.freq * (1. - self.width) if has_width else self.freq,
            reso=self.reso,
            highpass=True,
        )
        self._filter_low = filter_class(
            input=self._filter_high,
            freq=self.freq * (1. + self.width) if has_width else self.freq,
            reso=self.reso,
        )

    def state_vars(self) -> dict[str, VariableType]:
        return {
            **self._filter_low.state_vars(),
            **self._filter_high.state_vars(),
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        lines = [
            self._filter_high.gen_code(lookup),
            self._filter_low.gen_code(lookup),
            f"{self.output_name} = {self._filter_low.output_name}",
        ]
        return "\n".join(lines)


class FilterBandpass(BandpassBase):

    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            width: AudioArg = 0.,
    ):
        super().__init__(
            filter_class=Filter,
            input=input,
            freq=freq,
            reso=reso,
            width=width,
        )


class Filter24Bandpass(BandpassBase):

    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            width: AudioArg = 0.,
    ):
        super().__init__(
            filter_class=Filter24,
            input=input,
            freq=freq,
            reso=reso,
            width=width,
        )
