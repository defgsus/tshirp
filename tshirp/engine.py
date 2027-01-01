from __future__ import annotations
import textwrap
import time
from typing import Iterable

import numpy as np
import sounddevice

from .nodes import AudioNode, AudioArray
from .kernel import AudioKernel


class AudioEngine:
    """
    High-level wrapper around `AudioKernel`s with sounddevice playback.
    """
    def __init__(
            self,
            *nodes: AudioNode,
            volume: float = 1.,
            num_channels: int | Iterable[int] = 1,
            sample_rate: int = 48000,
            block_size: int = 1024,
    ):
        """
        Create a new AudioEngine.
        :param nodes: one or more `AudioNode`s. Each node is executed in a separate AudioKernel.
        :param volume: float master volume before clipping, defaults to 1.0
        :param num_channels: number of channels.
            An int defines the same number of channels for all AudioKernels.
            A list of ints defines separate number of channels for each AudioKernel.
        :param sample_rate: int, sampling rate for audio device
        :param block_size: int, block size of one audio frame
        """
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
    def stream(self) -> sounddevice.OutputStream:
        """
        Returns the sounddevice OutputStream, which is created lazily
        """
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
        """
        Start the sounddevice.OutputStream
        """
        self.stream.start()

    def stop(self) -> None:
        """
        Stop the sounddevice.OutputStream
        """
        self.stream.stop()

    def __enter__(self) -> AudioEngine:
        """
        Start the sounddevice.OutputStream until the end of the with-block
        """
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def position(self) -> int:
        """
        Returns the current sample position, aligned to self.block_size
        """
        return self.kernels[0].position

    @property
    def second(self) -> float:
        """
        Returns the current sample position in seconds, aligned to self.block_size
        """
        return self.kernels[0].second

    def note_on(
            self,
            position: int | float,
            freq: int | float,
            velocity: float = 1.,
            node_idx: int = 0,
            **variables,
    ):
        """
        Schedule a note-on event at the absolute position.

        Note-on events are always preceded by a note-off, so the note-on event happens 1 sample
        later as specified by `position`.

        For polyphonic channels, note-on events are routed to the channel that contained the oldest
        previous note-on event.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freq: float note frequency, int for note value (A4 = 69)
        :param velocity: float value for velocity/amplitude
        :param node_idx: int, the index of the AudioNode/AudioKernel to control
        :param variables: float|int value for any other variable defined with `NoteVar`
        """
        self.kernels[node_idx].note_on(position=position, freq=freq, velocity=velocity, **variables)

    def note_off(self, position: int | float, freq: int | float, node_idx: int = 0):
        """
        Schedule a note-off event at position.

        This turns off the note that was previously triggered with `note_on` and the same frequency.

        If no active note with the frequency exists, nothing happens.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freq: float note frequency, int for note value (A4 = 69)
        :param node_idx: int, the index of the AudioNode/AudioKernel to control
        """
        self.kernels[node_idx].note_off(position=position, freq=freq)

    def notes_on(self, position: int | float, *freqs: int | float, velocity: float = 1., node_idx: int = 0):
        """
        Schedule multiple note-on events at the absolute position.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freqs: one or more value of type float for note frequency or int for note value (A4 = 69)
        :param velocity: float value for velocity/amplitude of all notes
        :param node_idx: int, the index of the AudioNode/AudioKernel to control
        """
        self.kernels[node_idx].notes_on(position, *freqs, velocity=velocity)

    def notes_off(self, position: int | float, *freqs: int | float, node_idx: int = 0):
        """
        Schedule multiple note-off events at the absolute position.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freqs: one or more value of type float for note frequency or int for note value (A4 = 69)
        :param velocity: float value for velocity/amplitude of all notes
        :param node_idx: int, the index of the AudioNode/AudioKernel to control
        """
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
        """
        Schedule a control signal at an absolute position.

        :param name: str, name of the `Control` node
        :param position: absolute position for the event, int for sample position, float for seconds
        :param value: float or int value
        :param ramp: time to fade from current value to the new value.
            int for samples, float for seconds. zero means set new value immediately.
        :param channel: optionally control just one of the channels.
            If None, all channels are controlled.
        :param node_idx: int, the index of the AudioNode/AudioKernel to control
        """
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
        """
        Schedule many control signals, starting at an absolute position.

        :param name: str, name of the `Control` node
        :param position: absolute position for the event, int for sample position, float for seconds
        :param values_ramps: iterable of tuples of float or int values.
            The first entry in the tuple is the value to be set.
            The second entry defines the time to fade from current value to the next value.
            int for samples, float for seconds. zero means set new value immediately.
        :param channel: optionally control just one of the channels.
            If None, all channels are controlled.
        :param node_idx: int, the index of the AudioNode/AudioKernel to control
        """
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
        """
        Generate the audio samples.

        This method is thread-safe to the control methods. An audio-thread can call `generate`
        repeatedly while another thread can schedule new control signals, note-on/offs, etc..

        Each `AudioKernel.generate` method is called as many times it is required to
        generate the whole requested audio block.

        If the number of requested samples is not a multiple of the `block_size` then some samples
        are discarded! E.g. 150 requested samples when block_size is set to 100 will
        generate two blocks in the AudioKernel(s) and 50 samples are discarded afterwards.

        :param frames_or_seconds: int to specifiy number of frames to generate, float to specify length in seconds.
            If the number of requested samples is not a multiple of the `block_size` then some samples
            are discarded!
        :param output: optional numpy float32 array. If not specified, the array is created
            on the fly and returned. Must be at least of shape (1, frames).
        :param clip: if True, clip the output to range [-1.0, 1.0]
        :return: numpy float32 array. Either a newly allocated array or the provided `output` array
        """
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
        """
        Little debugging function to measure speed of the whole audio process.

        Prints the samples-per-seconds to stdout.

        :param num_blocks: int, the number of `block_size` blocks to run
        """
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
