import heapq
import itertools
import queue
import time
from multiprocessing.managers import Value
from typing import Iterable

import numpy as np
import sounddevice

from .nodes import AudioNode, AudioArray
from .compiler import compile_node
from .kernel import AudioKernel


class AudioEngine:

    def __init__(
            self,
            *nodes: AudioNode,
            num_channels: int | Iterable[int] = 1,
            sample_rate: int = 48000,
            block_size: int = 1024,
    ):
        if not nodes:
            raise ValueError("Expected at least one AudioNode")

        if isinstance(num_channels, int):
            self.num_channels = tuple(num_channels for _ in range(len(nodes)))
        else:
            self.num_channels = tuple(num_channels)
            if len(self.num_channels) != len(nodes):
                raise ValueError(f"Expected {len(nodes)} entries in num_channels, got {len(self.num_channels)}")

        self.nodes = nodes
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.kernels: tuple[AudioKernel, ...] = tuple(
            AudioKernel(
                node,
                sample_rate=self.sample_rate,
                block_size=self.block_size,
                num_channels=self.num_channels[i],
            )
            for i, node in enumerate(self.nodes)
        )

        self._stream = sounddevice.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()

    def __enter__(self) -> "AudioEngine":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def position(self) -> int:
        return self.kernels[0].position

    @property
    def second(self) -> float:
        return self.kernels[0].second

    def note_on(self, position: int | float, freq: int | float, velocity: float = 1., node_idx: int = 0):
        self.kernels[node_idx].note_on(position=position, freq=freq, velocity=velocity)

    def note_off(self, position: int | float, freq: int | float, node_idx: int = 0):
        self.kernels[node_idx].note_off(position=position, freq=freq)

    def generate(
            self,
            frames: int,
            output: AudioArray | None = None,
            clip: bool = True,
    ) -> AudioArray:
        if output is None:
            output = np.empty((frames, 1), dtype=np.float32)

        if frames <= self.block_size:
            for i, kernel in enumerate(self.kernels):
                kernel.generate(frames=frames, output=output, add_to_output=i > 0, clip=False)

        else:
            frames_generated = 0
            while frames_generated < frames:
                block_frames = min(self.block_size, frames - frames_generated)
                for i, kernel in enumerate(self.kernels):
                    kernel.generate(
                        frames=block_frames,
                        output=output[frames_generated: frames_generated + block_frames],
                        add_to_output=i > 0,
                        clip=False,
                    )
                frames_generated += block_frames

        if clip:
            np.clip(output, -1., 1., out=output)

        return output

    def _callback(
            self,
            outdata: np.ndarray,
            frames: int,
            time_info,
            status: sounddevice.CallbackFlags,
    ) -> None:
        self.generate(frames=frames, output=outdata)
