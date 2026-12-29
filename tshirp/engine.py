from __future__ import annotations
import textwrap
import time
from typing import Iterable

import numpy as np
import sounddevice

from .nodes import AudioNode, AudioArray
from .kernel import AudioKernel


class AudioEngine:

    def __init__(
            self,
            *nodes: AudioNode,
            volume: float = 1.,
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
        self.volume = volume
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
        self._stream: sounddevice.OutputStream | None = None
        self._buffer = np.zeros((1, self.block_size), dtype=np.float32)

    @property
    def stream(self):
        if self._stream is None:
            self._stream = sounddevice.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                latency="low",
                callback=self._callback,
            )
        return self._stream

    def start(self) -> None:
        self.stream.start()

    def stop(self) -> None:
        self.stream.stop()

    def __enter__(self) -> AudioEngine:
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

    def notes_on(self, position: int | float, *freqs: int | float, velocity: float = 1., node_idx: int = 0):
        self.kernels[node_idx].notes_on(position, *freqs, velocity=velocity)

    def notes_off(self, position: int | float, *freqs: int | float, node_idx: int = 0):
        self.kernels[node_idx].notes_off(position, *freqs)

    def control(
            self,
            name: str,
            position: int | float,
            value: int | float,
            ramp: int | float = 0,
            channel: int | None = None,
            node_idx: int = 0,
    ):
        self.kernels[node_idx].control(
            name=name,
            position=position,
            value=value,
            ramp=ramp,
            channel=channel,
        )

    def controls(
            self,
            name: str,
            position: int | float,
            values_ramps: Iterable[tuple[int | float, int | float]],
            channel: int | None = None,
            node_idx: int = 0,
    ):
        self.kernels[node_idx].controls(
            name=name,
            position=position,
            values_ramps=values_ramps,
            channel=channel,
        )

    def generate(
            self,
            frames_or_seconds: int | float,
            output: AudioArray | None = None,
            clip: bool = True,
    ) -> AudioArray:
        if isinstance(frames_or_seconds, float):
            frames = int(frames_or_seconds * self.sample_rate)
        elif isinstance(frames_or_seconds, int):
            frames = frames_or_seconds
        else:
            raise TypeError(f"Expected frames_or_seconds to be int or float, got {type(frames_or_seconds).__name__}")

        if output is None:
            next_blocksize = (frames + self.block_size - 1) // self.block_size * self.block_size
            output = np.zeros((1, next_blocksize), dtype=np.float32)

        if frames <= self.block_size:
            for i, kernel in enumerate(self.kernels):
                kernel.generate(output=output, add_to_output=i > 0, clip=False)

        else:
            frames_generated = 0
            while frames_generated < frames:
                for i, kernel in enumerate(self.kernels):
                    kernel.generate(
                        output=output[:, frames_generated: frames_generated + self.block_size],
                        add_to_output=i > 0,
                        clip=False,
                    )
                frames_generated += self.block_size

        if self.volume != 1.:
            np.multiply(output, self.volume, out=output)

        if clip:
            np.clip(output, -1., 1., out=output)

        if output.shape[1] != frames:
            output = output[:, :frames]

        return output

    def _callback(
            self,
            outdata: np.ndarray,
            frames: int,
            time_info,
            status: sounddevice.CallbackFlags,
    ) -> None:
        self.generate(frames_or_seconds=frames, output=self._buffer)
        outdata[:] = self._buffer.transpose()

    def benchmark(self, num_blocks: int = 1024):
        output = np.zeros((1, self.block_size), dtype=np.float32)
        block_seconds = []
        for i in range(num_blocks + 1):
            block_start_time = time.time()
            if i == 1:
                start_time = block_start_time
            self.generate(self.block_size, output=output)
            if i > 0:
                block_seconds.append(time.time() - block_start_time)

        seconds = time.time() - start_time
        samples_per_sec = num_blocks * self.block_size / seconds
        block_seconds = np.array(block_seconds)
        block_sps = self.block_size / block_seconds
        print(textwrap.dedent(f"""
        -- benchmark (block_size={self.block_size}, sample_rate={self.sample_rate}) --
        samples per second: {int(samples_per_sec):,}
        speed-up:           {samples_per_sec / self.sample_rate:,.3f} x real-time
        sps per block:      min {int(block_sps.min()):,}, max {int(block_sps.max()):,}, mean {int(block_sps.mean()):,}
        """))
