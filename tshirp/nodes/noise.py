import warnings
from typing import Literal

from .base import *


class Random(AudioNode):
    """
    Generates random numbers in the range [0, 1] whenever triggered.
    """
    def __init__(self, trigger: AudioNode, seed: int = 23):
        super().__init__()
        self.trigger = trigger
        self.seed = int(seed)
        if self.seed == 0:
            warnings.warn(f"A zero seed won't make any values in {self}")

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"random_state_{self.id}": self.seed,
            f"random_value_{self.id}": 0.,
            f"random_triggered_{self.id}": 0,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        state = f"random_state_{self.id}"
        value = f"random_value_{self.id}"
        triggered = f"random_triggered_{self.id}"

        lines = []
        trigger = get_value(self.trigger, lookup, lines)
        lines.append(f"""
if {triggered} == 0 and {trigger} > 0.:
    {triggered} = 1
    {state} ^= {state} >> np.uint64(12)
    {state} ^= {state} << np.uint64(25)
    {state} ^= {state} >> np.uint64(27)
    r = {state} * np.uint64(2685821657736338717)  # xorshift64*
    {value} = (r >> np.uint64(11)) * (1.0 / 9007199254740992.0) + .5
elif {triggered} != 0 and {trigger} <= 0.:
    {triggered} = 0
{self.output_name} = {value}
""".strip())
        return "\n".join(lines)



class Noise(AudioNode):

    def __init__(self, seed: int = 23):
        super().__init__()
        self.seed = int(seed)
        if self.seed == 0:
            warnings.warn(f"A zero seed won't make noise in {self}")

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"noise_{self.id}": self.seed,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        state = f"noise_{self.id}"
        return f"""
{state} ^= {state} >> np.uint64(12)
{state} ^= {state} << np.uint64(25)
{state} ^= {state} >> np.uint64(27)
r = {state} * np.uint64(2685821657736338717)  # xorshift64*
{self.output_name} = (r >> np.uint64(11)) * (2.0 / 9007199254740992.0)  
""".strip()


class SmoothNoise(AudioNode):

    def __init__(
            self,
            freq: AudioArg,
            seed: int = 23,
            interpolation: Literal["step", "linear", "cubic", "quintic", "heptic"] = "quintic",
            slopes: bool = False,
    ):
        """
        :param freq: float or AudioNode, the frequency in hz of the noise control points
        :param seed: int, start seed, must not be zero
        :param interpolation: str, type of interpolation between control points
        :param slopes: bool, whether to interpolate between values or slopes at control points
        """
        super().__init__()
        self.freq = freq
        self.seed = int(seed)
        self.interpolation = interpolation
        self.slopes = slopes
        if self.seed == 0:
            warnings.warn(f"A zero seed won't make noise in {self}")
        if self.slopes and self.interpolation == "step":
            warnings.warn(f"interpolation='step' and slopes=True does not really work in {self}")

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"perlin_noise_state_{self.id}": self.seed,
            f"perlin_noise_phase_{self.id}": 1.,
            f"perlin_noise_a_{self.id}": 0.,
            f"perlin_noise_b_{self.id}": 0.,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        state = f"perlin_noise_state_{self.id}"
        phase = f"perlin_noise_phase_{self.id}"
        a = f"perlin_noise_a_{self.id}"
        b = f"perlin_noise_b_{self.id}"
        lines = []
        freq = get_value(self.freq, lookup, lines)
        if self.interpolation == "step":
            interpol_eq = "0."
        elif self.interpolation == "linear":
            interpol_eq = "t"
        elif self.interpolation == "cubic":
            interpol_eq = "t * t * (3.0 - 2.0 * t)"
        elif self.interpolation == "quintic":
            interpol_eq = "t * t * t * (t * (t * 6.0 - 15.0) + 10.0)"
        elif self.interpolation == "heptic":
            interpol_eq = "t * t * t * t * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)))"
        else:
            raise ValueError(f"Invalid interpolation '{self.interpolation}'")

        if self.slopes:
            output_eq = f"2. * ((1. - f) * ({a} * t) + f * {b} * (t - 1.))"
        else:
            output_eq = f"({a} + ({b} - {a}) * f)"

        lines.append(f"""
t = {phase}
f = {interpol_eq}   
{self.output_name} = {output_eq} 
{phase} += max(0., {freq}) / sample_rate
while {phase} >= 1.0:
    {phase} -= 1.0
    {a} = {b}
    {state} ^= {state} >> np.uint64(12)
    {state} ^= {state} << np.uint64(25)
    {state} ^= {state} >> np.uint64(27)
    r = {state} * np.uint64(2685821657736338717)  # xorshift64*
    {b} = (r >> np.uint64(11)) * (2.0 / 9007199254740992.0) 
""".strip())
        return "\n".join(lines)

