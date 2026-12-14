import warnings
from typing import Literal

from .base import *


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

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"random_state_{self.id}": self.seed if isinstance(self.seed, int) else 0,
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

        state_init = ""
        if isinstance(self.seed, AudioNode):
            seed = get_value(self.seed, lookup, lines)
            state_init = f"""
    if {state} == 0:
        {state} = np.int64({seed})
"""
        lines.append(f"""
if {triggered} == 0 and {trigger} > 0.:
    {triggered} = 1{state_init}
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


class RandomAt(AudioNode):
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
        super().__init__()
        check_seed(seed)
        self.trigger = trigger or self._current_trigger()
        self.seed = seed

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"random_state_{self.id}": self.seed if isinstance(self.seed, int) else 0,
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

        state_init = ""
        if isinstance(self.seed, AudioNode):
            seed = get_value(self.seed, lookup, lines)
            state_init = f"""
    if {state} == 0:
        {state} = np.int64({seed})
"""
        lines.append(f"""
if {triggered} == 0 and {trigger} > 0.:
    {triggered} = 1{state_init}
    {state} ^= {state} >> np.uint64(12)
    {state} ^= {state} << np.uint64(25)
    {state} ^= {state} >> np.uint64(27)
    r = {state} * np.uint64(2685821657736338717)  # xorshift64*
    {value} = (r >> np.uint64(11)) * (1.0 / 9007199254740992.0) + .5
else:
    if {trigger} <= 0:
        {triggered} = 0
    {value} = 0
{self.output_name} = {value}
""".strip())
        return "\n".join(lines)


class Noise(AudioNode):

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

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"noise_{self.id}": self.seed if isinstance(self.seed, int) else 0,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        state = f"noise_{self.id}"

        lines = []
        state_init = ""
        if isinstance(self.seed, AudioNode):
            seed = get_value(self.seed, lookup, lines)
            state_init = f"""
if {state} == 0:
    {state} = np.int64({seed})
"""
        lines.append(f"""{state_init}
{state} ^= {state} >> np.uint64(12)
{state} ^= {state} << np.uint64(25)
{state} ^= {state} >> np.uint64(27)
r = {state} * np.uint64(2685821657736338717)  # xorshift64*
{self.output_name} = (r >> np.uint64(11)) * (2.0 / 9007199254740992.0)  
""".strip())
        return "\n".join(lines)


class SmoothNoise(AudioNode):

    def __init__(
            self,
            freq: AudioArg,
            seed: int | AudioNode = 23,
            interpolation: Literal["step", "linear", "cubic", "quintic", "heptic"] = "quintic",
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
        self.interpolation = interpolation
        self.slopes = slopes
        if self.slopes and self.interpolation == "step":
            warnings.warn(f"interpolation='step' and slopes=True does not really work in {self}")

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"perlin_noise_state_{self.id}": self.seed if isinstance(self.seed, int) else 0,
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

        state_init = ""
        if isinstance(self.seed, AudioNode):
            seed = get_value(self.seed, lookup, lines)
            state_init = f"""
    if {state} == 0:
        {state} = np.int64({seed})
"""

        lines.append(f"""
t = {phase}
f = {interpol_eq}   
{self.output_name} = {output_eq} 
{phase} += max(0., {freq}) / sample_rate
while {phase} >= 1.0:
    {phase} -= 1.0
    {a} = {b}{state_init}
    {state} ^= {state} >> np.uint64(12)
    {state} ^= {state} << np.uint64(25)
    {state} ^= {state} >> np.uint64(27)
    r = {state} * np.uint64(2685821657736338717)  # xorshift64*
    {b} = (r >> np.uint64(11)) * (2.0 / 9007199254740992.0) 
""".strip())
        return "\n".join(lines)

