import hashlib
import numpy as np
from typing import Literal


class FunctionBase:
    """
    Base for separate numba-compiled functions used by the kernel.

    Store as members of AudioNode and call them from within the AudioNode.__call__ method.

    Functions with the same parameters merge to the same name.
    Use this class to create different code depending on the constructor parameters.
    """

    def __init_subclass__(cls, **kwargs):
        cls._id_map: dict[bytes, int] = {}

    def __init__(self, **kwargs):
        sorted_kwargs = {k: kwargs[k] for k in sorted(kwargs)}
        hash = hashlib.sha256(repr(sorted_kwargs).encode()).digest()
        if hash not in self._id_map:
            self._id_map[hash] = len(self._id_map) + 1

        self.kwargs = sorted_kwargs
        self.id = self._id_map[hash]
        self.name = f"{self.__class__.__name__.lower()}_{self.id}"

    def __repr__(self):
        kwargs = ", ".join(f"{k}={repr(v)}" for k, v in self.kwargs.items())
        return f"{self.__class__.__name__}({kwargs})"

    def __hash__(self):
        return hash(self.name)

    def __call__(self, *args, **kwargs) -> str:
        """
        Overload __call__ to define the function parameters and return the code to be executed
        as string.

        E.g.:
            def __call__(self, a: float, b: float):
                return "return a * b"
        """
        raise NotImplementedError # pragma nocover


InterpolationType = Literal["step", "linear", "cubic", "quintic", "heptic"]
InterpolationTypeNoStep = Literal["linear", "cubic", "quintic", "heptic"]


class Interpolation(FunctionBase):
    """
    Interpolation function t -> t* for t in range [0, 1]
    """
    INTERPOLATIONS = ["step", "linear", "cubic", "quintic", "heptic"]

    def __init__(
            self,
            type: InterpolationType,
    ):
        super().__init__(type=type)

    def __call__(self, t: np.float32):
        mode = self.kwargs["type"]
        if mode == "step":
            return "return 0."
        elif mode == "linear":
            return "return t"
        elif mode == "cubic":
            return "return t * t * (3.0 - 2.0 * t)"
        elif mode == "quintic":
            return "return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)"
        elif mode == "heptic":
            return "return t * t * t * t * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)))"
        else:
            raise ValueError(f"Unknown interpolation type '{mode}'")
