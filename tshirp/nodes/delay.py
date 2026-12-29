from .base import *


class Delay(AudioNode):
    input: Parameter
    seconds: Parameter
    feedback: Parameter
    pos: State
    buffer: State

    def __init__(
            self,
            input: AudioNode,
            seconds: AudioArg = .1,
            feedback: AudioArg = 0.,
            buffer_size: int = 65536,
    ):
        super().__init__()
        self.input = input
        self.seconds = seconds
        self.feedback = feedback
        self.pos = 0
        self.buffer = np.zeros((buffer_size, ), dtype=np.float32)

    def __call__(self): # pragma nocover
        read_pos_f = self.pos - self.seconds * self.sample_rate
        read_pos = int(read_pos_f)
        f = read_pos_f - read_pos
        buffer_size = self.buffer.shape[0]
        b1 = self.buffer[read_pos % buffer_size]
        b2 = self.buffer[(read_pos + 1) % buffer_size]
        self.output = b1 + f * (b2 - b1)
        self.buffer[self.pos] = self.input + self.feedback * self.output
        self.pos = (self.pos + 1) % buffer_size
