from types import SimpleNamespace
from typing import Callable

import numpy as np

from sounddevice import CallbackFlags


class OutputStream:
    def __init__(
            self,
            samplerate: int,
            blocksize: int,
            channels: int,
            dtype: str,
            callback: Callable,
            **kwargs,
    ):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.active = False
        self.kwargs = kwargs
        self._pos = 0

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.active = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def pull_blocks(self, num_blocks: int = 1):
        """
        Call the callback `num_blocks` times and return concatenated output
        of shape (1, num_blocks * block_size)
        """
        assert self.active, "stream not started"
        blocks = []
        for _ in range(num_blocks):
            out = np.full((self.blocksize, self.channels), np.nan, self.dtype)
            now = self._pos / self.samplerate
            time = SimpleNamespace(currentTime=now, outputBufferDacTime=now)
            self.callback(out, self.blocksize, time, None)
            blocks.append(out)
            self._pos += self.blocksize
            if not self.active:
                break

        return np.concatenate(blocks).transpose()
