from .base import *


class Input(AudioNode):
    """
    Audio input
    """
    input: Constant

    def __init__(
            self,
    ):
        super().__init__()
        # actual size will be set by AudioKernel's block_size
        self.input = np.zeros(1, dtype=np.float32)

    def __call__(self): # pragma nocover
        self.output = self.input[self.frame]
