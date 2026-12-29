from typing import Literal

from .base import *


class Log(AudioNode):
    """
    Wrap around a node to log it's min/max/av values for given `window_size` during rendering
    """
    input: Parameter
    buffer: State
    buf_pos: State

    def __init__(
            self,
            input: AudioNode,
            window_size: int = 48000,
    ):
        super().__init__()
        self.input = input
        self.buffer = np.zeros(window_size, dtype=np.float32)
        self.buf_pos = 0

    def __call__(self): # pragma nocover
        self.buffer[self.buf_pos] = self.input
        self.buf_pos += 1
        if self.buf_pos >= self.buffer.shape[0]:
            print("min:", self.buffer.min().item(), "max:", self.buffer.max().item(), "av:", self.buffer.mean().item())
            self.buf_pos = 0
        self.output = self.input
