import time

import numpy as np
import sounddevice

from .nodes import AudioNode, AudioArray
from .compiler import compile_node


class AudioEngine:

    def __init__(
            self,
            node: AudioNode,
            num_channels: int = 1,
            sample_rate: int = 48000,
            block_size: int = 1024,
    ):
        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.node = node
        self._kernel, self._init_states_f32, self._init_states_i64 = compile_node(self.node)
        self._buffer = np.zeros((self.num_channels, self.block_size,), dtype=np.float32)
        self._state_f32 = np.array(list(self._init_states_f32.values()), dtype=np.float32)[None, ...].repeat(self.num_channels, axis=0)
        self._state_i64 = np.array(list(self._init_states_i64.values()), dtype=np.int64)[None, ...].repeat(self.num_channels, axis=0)

        self._stream = sounddevice.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )

    def benchmark(self, num_blocks: int = 500):
        state_f32 = self._state_f32.copy()
        state_i64 = self._state_i64.copy()
        for i in range(num_blocks + 1):
            if i == 1:
                start_time = time.time()
            self._kernel(self._buffer, state_f32, state_i64, self.sample_rate)
        took = time.time() - start_time
        sam_per_sec = self.block_size * num_blocks / took
        speedup = self.block_size * num_blocks / took / self.sample_rate
        print(f"block_size: {self.block_size}, num_blocks={num_blocks}")
        print(f"kernel:     {int(sam_per_sec):,} samples/sec, speedup x{speedup:.2f}")

    def generate(self, frames: int) -> AudioArray:
        buffer = np.zeros((self.num_channels, frames,), dtype=np.float32)
        self._kernel(buffer, self._state_f32, self._state_i64, self.sample_rate)
        buffer = np.sum(buffer, axis=0)
        np.clip(buffer, -1., 1., out=buffer)
        return buffer

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()

    def __enter__(self) -> "AudioEngine":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _callback(
            self,
            outdata: np.ndarray,
            frames: int,
            time_info,
            status: sounddevice.CallbackFlags,
    ) -> None:
        buffer = self._buffer[:, :frames]
        self._kernel(buffer, self._state_f32, self._state_i64, self.sample_rate)
        buffer = np.sum(buffer, axis=0, keepdims=True)
        np.clip(buffer, -1., 1., out=buffer)
        outdata[:] = buffer.transpose()
