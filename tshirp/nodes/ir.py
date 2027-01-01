import rocket_fft

from .base import *


class ImpulseResponse(AudioNode):
    input: Parameter
    impulse: Constant

    in_buf: State
    out_buf: State
    spectra: State
    buf_pos: State
    slot: State

    def __init__(
            self,
            input: AudioNode,
            impulse: AudioArray,
            partition: int = 512,
    ):
        """
        Create new ImpulseResponse instance.

        :param input: AudioNode to convolve
        :param impulse: 1-dim numpy array
        :param partition: int, size of one FFT block.
            The output of this node will be delay by this number of samples.
            If you choose a non-power-of-two, consider using `rocket_fft.next_fast_len(your_length)`
            to find a partition size that is fast to calculate.
        """
        super().__init__()
        self.input = input
        P = partition
        K = (len(impulse) + P - 1) // P
        padded = np.zeros(K * P, dtype=np.float32)
        padded[:len(impulse)] = impulse
        self.impulse = np.fft.rfft(padded.reshape(K, P), n=2 * P, axis=1)
        self.in_buf = np.zeros(2 * P, dtype=np.float32)  # previous + current
        self.out_buf = np.zeros(P, dtype=np.float32)
        self.spectra = np.zeros((K, P + 1), dtype=np.complex64)
        self.buf_pos = 0
        self.slot = 0

    def __call__(self): # pragma nocover
        P = self.out_buf.shape[0]
        K = self.impulse.shape[0]
        self.in_buf[P + self.buf_pos] = self.input
        self.output = self.out_buf[self.buf_pos]
        self.buf_pos += 1
        if self.buf_pos == P:
            self.buf_pos = 0
            self.spectra[self.slot] = np.fft.rfft(self.in_buf)
            acc = np.zeros(P + 1, dtype=np.complex128)
            for k in range(K):
                acc += self.spectra[(self.slot - k) % K] * self.impulse[k]
            self.out_buf[:] = np.fft.irfft(acc)[P:]
            self.in_buf[:P] = self.in_buf[P:]
            self.slot = (self.slot + 1) % K
