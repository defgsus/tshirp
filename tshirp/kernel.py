import heapq
import itertools
import queue
import time
from typing import Iterable

import numpy as np
import sounddevice

from .nodes import AudioNode, AudioArray
from .compiler import compile_node, KernelCode
from .util import midi_to_freq


class AudioKernel:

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

        self._position = 0
        self._queue = queue.SimpleQueue()
        self._heap: list[tuple[int, int, dict]] = []   # (sample, seq, event)
        self._counter = itertools.count()
        self._channel_note: list[float | None] = [None] * self.num_channels
        self._channel_note_age: list[int | None] = [None] * self.num_channels
        self._note_to_channel: dict[float, int] = {}

        self._kernel, self._code = compile_node(self.node)

        self._control_name_map: dict[str, int] = {
            name: i
            for i, name in enumerate(self._code.control_names)
        }
        self._buffer = np.zeros((self.num_channels, self.block_size), dtype=np.float32)
        # (ch, bs, (velocity, freq))
        self._notes = np.zeros((self.num_channels, self.block_size, 2), dtype=np.float32)
        self._notes_next = np.zeros((self.num_channels, self.block_size, 2), dtype=np.float32)
        # (ch, bs, nctrls * (trigger, value, step_size))
        self._controls = np.zeros((self.num_channels, self.block_size, len(self._code.control_names) * 3), dtype=np.float32)
        # (channels, state_vars)
        self._state_f32 = (
            np.array(list(self._code.state_vars_f32.values()), dtype=np.float32)
            [None, ...].repeat(self.num_channels, axis=0)
        )
        # (channels, state_vars)
        self._state_i64 = (
            np.array(list(self._code.state_vars_i64.values()), dtype=np.int64)
            [None, ...].repeat(self.num_channels, axis=0)
        )
        # name -> (channels, buffer_size, ...)
        self._state_buffers = {
            f"{name}_ch": buf[None, ...].repeat(self.num_channels, axis=0)
            for name, buf in self._code.state_vars_buffer.items()
        }

    def benchmark(self, num_blocks: int = 500):
        state_f32 = self._state_f32.copy()
        state_i64 = self._state_i64.copy()
        for i in range(num_blocks + 1):
            if i == 1:
                start_time = time.time()
            self._kernel(
                self._buffer,
                state_f32,
                state_i64,
                self._notes,
                self._controls,
                self.sample_rate,
                **self._code.const_vars,
                **self._state_buffers,
            )
        took = time.time() - start_time
        sam_per_sec = self.block_size * num_blocks / took
        speedup = self.block_size * num_blocks / took / self.sample_rate
        print(f"block_size: {self.block_size}, num_blocks={num_blocks}")
        print(f"kernel:     {int(sam_per_sec):,} samples/sec, speedup x{speedup:.2f}")

    @property
    def position(self) -> int:
        return self._position

    @property
    def second(self) -> float:
        return self._position / self.sample_rate

    def note_on(self, position: int | float, freq: int | float, velocity: float = 1.):
        if isinstance(position, float):
            position = int(position * self.sample_rate)
        if isinstance(freq, int):
            freq = midi_to_freq(freq)
        self._queue.put((position, {"note_on": {"freq": freq, "velocity": velocity}}))

    def note_off(self, position: int | float, freq: int | float):
        if isinstance(position, float):
            position = int(position * self.sample_rate)
        if isinstance(freq, int):
            freq = midi_to_freq(freq)
        self._queue.put((position, {"note_off": {"freq": freq}}))

    def notes_on(self, position: int | float, *freqs: int | float, velocity: float = 1.):
        for freq in freqs:
            self.note_on(position, freq, velocity)

    def notes_off(self, position: int | float, *freqs: int | float):
        for freq in freqs:
            self.note_off(position, freq)

    def control(
            self,
            name: str,
            position: int | float,
            value: int | float,
            ramp: int | float = 0,
            channel: int | None = None,
    ):
        if isinstance(position, float):
            position = int(position * self.sample_rate)
        if isinstance(ramp, int):
            ramp = ramp / self.sample_rate
        self._queue.put((position, {"control": {
            "index": self._control_name_map[name],
            "step_size": min(1., max(0., 1. / ramp / self.sample_rate )) if ramp > 0. else 1.,
            "value": value,
            "channel": channel,
        }}))

    def controls(
            self,
            name: str,
            position: int | float,
            values_ramps: Iterable[tuple[int | float, int | float]],
            channel: int | None = None,
    ):
        if isinstance(position, float):
            position = int(position * self.sample_rate)
        for value, ramp in values_ramps:
            if isinstance(ramp, int):
                ramp = ramp / self.sample_rate
            self._queue.put((position, {"control": {
                "index": self._control_name_map[name],
                "step_size": min(1., max(0., 1. / ramp / self.sample_rate )) if ramp > 0. else 1.,
                "value": value,
                "channel": channel,
            }}))
            position += int(ramp * self.sample_rate)

    def generate(
            self,
            frames: int,
            output: AudioArray | None = None,
            add_to_output: bool = False,
            clip: bool = True,
    ) -> AudioArray:
        if frames > self.block_size:
            raise AssertionError(f"frames must be <= block_size {self.block_size}, got {frames}")

        # get from queue and push to heap
        try:
            while True:
                sample, event = self._queue.get_nowait()
                heapq.heappush(self._heap, (sample, next(self._counter), event))
        except queue.Empty:
            pass

        self._notes, self._notes_next = self._notes_next, self._notes
        self._notes_next[:] = self._notes[:, -1:, :]
        #self._notes[:] = self._notes[:, -1, :]
        self._controls[:] = 0.
        # fire heap events for block
        while self._heap and self._heap[0][0] < self._position + frames:
            sample, _, event = heapq.heappop(self._heap)
            self._handle_event(sample, event)

        if output is None:
            add_to_output = False
            output = np.empty((frames, 1), dtype=np.float32)

        buffer = self._buffer[:, :frames]
        self._kernel(
            buffer,
            self._state_f32,
            self._state_i64,
            self._notes,
            self._controls,
            self.sample_rate,
            **self._code.const_vars,
            **self._state_buffers,
        )
        buffer = np.sum(buffer, axis=0, keepdims=True)
        if clip:
            np.clip(buffer, -1., 1., out=buffer)

        if add_to_output:
            output[:frames] += buffer.transpose()
        else:
            output[:frames] = buffer.transpose()

        self._position += frames

        return output

    def _handle_event(self, sample: int, event: dict):
        block_pos = sample - self._position
        if block_pos < 0:
            return

        if data := event.get("note_on"):
            ch = self._get_free_channel()
            # print(f"NOTE ch={ch}, freq={data['freq']}")
            #if block_pos > 0:
            #    self._notes[ch, block_pos - 1, 0] = 0
            if 0:
                self._notes[ch, block_pos:, 0] = data["velocity"]
                self._notes[ch, block_pos:, 1] = data["freq"]
                self._notes_next[ch, :, 0] = data["velocity"]
                self._notes_next[ch, :, 1] = data["freq"]
            else:
                self._notes[ch, block_pos, :] = 0
                self._notes[ch, block_pos+1:, 0] = data["velocity"]
                self._notes[ch, block_pos+1:, 1] = data["freq"]
                self._notes_next[ch, :, 0] = data["velocity"]
                self._notes_next[ch, :, 1] = data["freq"]
            self._channel_note[ch] = data["freq"]
            self._channel_note_age[ch] = sample
            self._note_to_channel[data["freq"]] = ch

        if data := event.get("note_off"):
            ch = self._note_to_channel.get(data["freq"])
            if ch is not None:
                if 0:
                    self._notes[ch, block_pos:, :] = 0
                    self._notes_next[ch, :, :] = 0
                else:
                    self._notes[ch, block_pos+1:, :] = 0
                    self._notes_next[ch, :, :] = 0
                self._channel_note[ch] = None
                self._channel_note_age[ch] = None
                self._note_to_channel.pop(data["freq"])

        if data := event.get("control"):
            ch_slice = slice(None, None)
            if data["channel"] is not None:
                ch_slice = slice(data["channel"], data["channel"] + 1)
            self._controls[ch_slice, block_pos, data["index"] * 3: data["index"] * 3 + 3] = [
                1., data["value"], data["step_size"]
            ]

    def _get_free_channel(self) -> int:
        for ch, note in enumerate(self._channel_note):
            if note is None:
                return ch
        return min(range(len(self._channel_note_age)), key=self._channel_note_age.__getitem__)
