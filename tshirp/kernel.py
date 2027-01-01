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
    """
    Wrapper around a network of AudioNodes for compiling, processing and control flow.

    The node network is compiled in the constructor.

    `AudioKernel.note_on()` and other methods allow scheduling inputs values.

    `AudioKernel.generate()` calls the compiled kernel and generates one block of audio samples.

    All methods are thread-safe with respect to `AudioKernel.generate`.
    """
    def __init__(
            self,
            node: AudioNode,
            num_channels: int = 1,
            sample_rate: int = 48000,
            block_size: int = 1024,
    ):
        """
        Create a new AudioKernel for the given AudioNode network.

        :param node: AudioNode, the output node of the audio network
        :param num_channels: int, number of polyphonic channels
        :param sample_rate: int, number of samples per second
        :param block_size: int, size of one buffer
        """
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
        # buffer to mix into
        self._buffer = np.zeros((self.num_channels, self.block_size), dtype=np.float32)
        # pre-created zeroes when Input node present but no `input` provided to `generate`
        self._input_zeros = np.zeros((self.block_size,), dtype=np.float32)
        # (ch, bs, (velocity, note_vars...))
        self._notes = np.zeros((self.num_channels, self.block_size, len(self._code.note_vars) + 1), dtype=np.float32)
        # next block
        self._notes_next = np.zeros_like(self._notes)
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

    @property
    def position(self) -> int:
        """
        Returns the current sample position, aligned to self.block_size
        """
        return self._position

    @property
    def second(self) -> float:
        """
        Returns the current sample position in seconds, aligned to self.block_size
        """
        return self._position / self.sample_rate

    def note_on(
            self,
            position: int | float,
            freq: int | float,
            velocity: float = 1.,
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
        :param variables: float|int value for any other variable defined with `NoteVar`
        """
        if isinstance(position, float):
            position = int(position * self.sample_rate)
        if isinstance(freq, int):
            freq = midi_to_freq(freq)
        self._queue.put((position, {"note_on": {"freq": freq, "velocity": velocity, **variables}}))

    def note_off(self, position: int | float, freq: int | float):
        """
        Schedule a note-off event at position.

        This turns off the note that was previously triggered with `note_on` and the same frequency.

        If no active note with the frequency exists, nothing happens.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freq: float note frequency, int for note value (A4 = 69)
        """
        if isinstance(position, float):
            position = int(position * self.sample_rate)
        if isinstance(freq, int):
            freq = midi_to_freq(freq)
        self._queue.put((position, {"note_off": {"freq": freq}}))

    def notes_on(self, position: int | float, *freqs: int | float, velocity: float = 1.):
        """
        Schedule multiple note-on events at the absolute position.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freqs: one or more value of type float for note frequency or int for note value (A4 = 69)
        :param velocity: float value for velocity/amplitude of all notes
        """
        for freq in freqs:
            self.note_on(position, freq, velocity)

    def notes_off(self, position: int | float, *freqs: int | float):
        """
        Schedule multiple note-off events at the absolute position.

        :param position: absolute position for the event, int for sample position, float for seconds
        :param freqs: one or more value of type float for note frequency or int for note value (A4 = 69)
        :param velocity: float value for velocity/amplitude of all notes
        """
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
        """
        Schedule a control signal at an absolute position.

        :param name: str, name of the `Control` node
        :param position: absolute position for the event, int for sample position, float for seconds
        :param value: float or int value
        :param ramp: time to fade from current value to the new value.
            int for samples, float for seconds. zero means set new value immediately.
        :param channel: optionally control just one of the channels.
            If None, all channels are controlled.
        """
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
        """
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
            output: AudioArray | None = None,
            input: AudioArray | None = None,
            add_to_output: bool = False,
            clip: bool = True,
            multi_channel: bool = False,
    ) -> AudioArray:
        """
        Generate one block of audio samples of size `block_size`

        Note-on/off and control signals are handled for the block.

        This method is thread-safe to all other methods. An audio-thread can call `generate`
        repeatedly while another thread can schedule new control signals.

        :param output: optional numpy float32 array. If not specified, the array is created
            on the fly and returned. Must be at least of shape (1, block_size)
            or (num_channels, block_size) when `multi_channel` is True.
        :param input: optional numpy float32 array of shape (block_size,) used by `Input` nodes.
        :param add_to_output: if True and `output` is given as well, then add the current
            audio block to the `output` array, otherwise replace the values.
        :param clip: if True, clip the output to range [-1.0, 1.0]
        :param multi_channel: bool.
            If False, output is of shape (1, block_size) and all kernel channels are added together.
            If True, output is of shape (num_channels, block_size)
        :return: numpy float32 array. Either a newly allocated array or the provided `output` array
        """
        # get from queue and push to heap
        try:
            while True:
                sample, event = self._queue.get_nowait()
                heapq.heappush(self._heap, (sample, next(self._counter), event))
        except queue.Empty:
            pass

        # set _notes to _notes_next
        self._notes, self._notes_next = self._notes_next, self._notes
        # and set full _notes_next to last entry of _notes
        self._notes_next[:] = self._notes[:, -1:, :]
        self._controls[:] = 0.

        # fire heap events for block
        while self._heap and self._heap[0][0] < self._position + self.block_size:
            sample, _, event = heapq.heappop(self._heap)
            self._handle_event(sample, event)

        # get audio input
        if self._code.has_input_var:
            if input is None:
                input = self._input_zeros
            else:
                if input.ndim != 1 or input.shape[0] < self.block_size:
                    raise ValueError(f"Expected input of shape at least (block_size,), got {input.shape}")

        self._kernel(
            self._buffer,
            self._state_f32,
            self._state_i64,
            self._notes,
            self._controls,
            self._position,
            self.sample_rate,
            **({"audio_input": input} if input is not None else {}),
            **self._code.const_vars,
            **self._state_buffers,
        )

        if not multi_channel:
            buffer = np.sum(self._buffer, axis=0, keepdims=True)
            if clip:
                np.clip(buffer, -1., 1., out=buffer)
        else:
            buffer = self._buffer
            if clip:
                buffer = np.clip(buffer, -1., 1.)

        if add_to_output and output is not None:
            output[:, :self.block_size] += buffer
        elif output is None:
            output = buffer.copy()
        else:
            output[:, :self.block_size] = buffer

        self._position += self.block_size

        return output

    def _handle_event(self, sample: int, event: dict):
        block_pos = sample - self._position
        if block_pos < 0: # pragma nocover
            return

        if data := event.get("note_on"):
            ch = self._get_free_channel()
            # write note-off first
            self._notes[ch, block_pos, :] = 0
            # write note-on to all future samples
            velo = data.pop("velocity")
            self._notes[ch, block_pos+1:, 0] = velo
            # and extend to the next block
            self._notes_next[ch, :, 0] = velo
            # same for all other note variables
            for key, idx in self._code.note_vars.items():
                value = data.get(key)
                if value is None:
                    value = self._code.note_vars_defaults.get(key)
                if value is not None:
                    self._notes[ch, block_pos+1:, idx] = value
                    self._notes_next[ch, :, idx] = value
            # store freq/channel mapping
            self._channel_note[ch] = data["freq"]
            self._note_to_channel[data["freq"]] = ch
            self._channel_note_age[ch] = sample

        if data := event.get("note_off"):
            ch = self._note_to_channel.get(data["freq"])
            if ch is not None:
                self._notes[ch, block_pos+1:, 0] = 0
                self._notes_next[ch, :, 0] = 0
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
