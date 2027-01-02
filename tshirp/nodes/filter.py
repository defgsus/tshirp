from typing import Type

from .base import *


class Follow(AudioNode):
    input: Parameter
    sec: Parameter
    value: State

    def __init__(
            self,
            input: AudioNode,
            sec: AudioArg,
    ):
        super().__init__()
        self.input = input
        self.sec = sec
        self.value = 0.

    def __call__(self): # pragma nocover
        self.value += (self.input - self.value) * (
            -np.expm1(np.log(0.01) / (self.sec * self.sample_rate))
        )
        self.output = self.value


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

    def __call__(self): # pragma nocover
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
        self.calc_output()

    def calc_output(self): # pragma nocover
        self.output = v2


class FilterHP(FilterLP):
    output_lp: Output

    def calc_output(self): # pragma nocover
        self.output = self.input - v2
        self.output_lp = v2


class FilterBP(AudioNode):
    lp: Parameter
    hp: Parameter

    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            width: AudioArg = 0.,
    ):
        super().__init__()
        self.hp = FilterHP(input, freq * (1. - width), reso)
        self.lp = FilterLP(self.hp, freq * (1. + width), reso)

    def __call__(self): # pragma nocover
        self.output = self.lp



class FilterLP24(AudioNode):
    """
    24db/oct filter
    adapted from https://musicdsp.org/archive.php?classid=3#196 (azertopia@free.fr)
    """
    input: Parameter
    freq: Parameter
    reso: Parameter

    y1: State
    y2: State
    y3: State
    y4: State
    oldx: State
    oldy1: State
    oldy2: State
    oldy3: State
    oldy4: State
    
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
        self.y1 = 0.
        self.y2 = 0.
        self.y3 = 0.
        self.y4 = 0.
        self.oldx = 0.
        self.oldy1 = 0.
        self.oldy2 = 0.
        self.oldy3 = 0.
        self.oldy4 = 0.
    
    def __call__(self): # pragma nocover
        f = 2.0 * max(1., self.freq) / self.sample_rate
        fc = f * (1.8 - 0.8 * f)
        fc2 = 2.0 * fc - 1.0
        t = (1.0 - fc) * 1.386249
        t2 = 12.0 + t * t
        rc = self.reso * (t2 + 6.0 * t) / (t2 - 6.0 * t)
        
        x = self.input - rc * self.y4
        
        self.y1 = fc * x       + fc * self.oldx  - fc2 * self.y1
        self.y2 = fc * self.y1 + fc * self.oldy1 - fc2 * self.y2
        self.y3 = fc * self.y2 + fc * self.oldy2 - fc2 * self.y3
        self.y4 = fc * self.y3 + fc * self.oldy3 - fc2 * self.y4
        self.y4 = max(-1, min(1., self.y4 - self.y4 * self.y4 * self.y4 / 6. ))

        self.oldx = x
        self.oldy1 = self.y1 + 0.0000001
        self.oldy2 = self.y2 + 0.0000001
        self.oldy3 = self.y3 + 0.0000001
        self.oldy4 = self.y4
        self.calc_output()

    def calc_output(self): # pragma nocover
        self.output = self.y4 * 4.


class FilterHP24(FilterLP24):
    def calc_output(self): # pragma nocover
        self.output = self.input - self.y4 * 4.


class FilterBP24(AudioNode):
    lp: Parameter
    hp: Parameter

    def __init__(
            self,
            input: AudioNode,
            freq: AudioArg,
            reso: AudioArg = 0.,
            width: AudioArg = 0.,
    ):
        super().__init__()
        self.hp = FilterHP24(input, freq * (1. - width), reso)
        self.lp = FilterLP24(self.hp, freq * (1. + width), reso)

    def __call__(self): # pragma nocover
        self.output = self.lp
