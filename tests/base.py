import io
import ast
import textwrap
import unittest
import contextlib
from typing import Iterable

import numpy as np

from tshirp import *
from tshirp.compiler import CompileError, get_node_code, get_kernel_code
from tshirp.kernel import AudioKernel


class TestBase(unittest.TestCase):
    maxDiff = None

    def setUp(cls):
        AudioNode.reset_ids()

    def node_code(self, node: AudioNode) -> str:
        code = get_node_code(node)
        return ast.unparse(code.statements)

    def kernel_code(self, node: AudioNode) -> str:
        code = get_kernel_code(node)
        return code.code

    def assert_node_code(self, node: AudioNode, expected_code: str, id: int = 1):
        node.id = id
        self.assertEqual(
            textwrap.dedent(expected_code).strip(),
            self.node_code(node).strip()
        )

    def assert_compiles(self, node: AudioNode):
        try:
            AudioEngine(node).generate(1000)
        except:
            print(self.kernel_code(node))
            raise

    def flat_array(self, audio: AudioArray) -> AudioArray:
        if audio.ndim == 1:
            return audio
        elif audio.ndim == 2:
            if audio.shape[0] == 1:
                return audio[0]

        raise ValueError(f"Expected audio of shape (N,) or (1, N), got {audio.shape}")

    def dump_audio(
            self,
            audio: AudioArray,
            width: int = 80,
            height: int = 17,
            ret_lines: bool = False,
    ) -> list[str] | None:
        audio = self.flat_array(audio)
        grid = [[0] * width for _ in range(height)]

        for i, sample in enumerate(audio):
            x = int(i / audio.shape[0] * width)
            y = height - 1 - round((sample + 1.) * (height - 1) / 2.)
            if 0 <= y < height:
                grid[y][x] += 1

        lines = [
            "".join("#" if cell else "." for cell in line)
            for line in grid
        ]
        if ret_lines:
            return lines
        else:
            for line in lines:
                print(f'"{line}",')

    def assert_audio(
            self,
            audio: AudioArray,
            expected_lines: list[str],
    ):
        lines = self.dump_audio(
            audio=audio,
            width=len(expected_lines[0]),
            height=len(expected_lines),
            ret_lines=True,
        )
        if expected_lines != lines:
            expected_lines = f"\n".join(f'"{line}",' for line in expected_lines)
            lines = f"\n".join(f'"{line}",' for line in lines)
            raise AssertionError(
                f"Expected:\n{expected_lines}\nGot:\n{lines}"
            )

    def assert_audio_multichan(
            self,
            audio: AudioArray,
            expected_lines: list[list[str]],
    ):
        if audio.ndim != 2:
            raise AssertionError(f"Expected 2D audio array, got {audio.shape}")
        for i, (chan, exp_lines) in enumerate(zip(audio, expected_lines)):
            with self.subTest(channel=i):
                self.assert_audio(chan, exp_lines)
        if audio.shape[0] != len(expected_lines):
            raise AssertionError(
                f"Number of channels does not match, expected {len(expected_lines)}, got {audio.shape[0]}"
            )

    def assert_node_audio(
            self,
            node: AudioNode,
            expected_lines: list[str],
            seconds: float = 1.,
    ):
        engine = AudioEngine(node)
        self.assert_engine_audio(engine, expected_lines, seconds)

    def assert_engine_audio(
            self,
            engine: AudioEngine,
            expected_lines: list[str],
            seconds: float = 1.,
    ):
        try:
            output = engine.generate(int(seconds * engine.sample_rate))
            self.assert_audio(output, expected_lines)
        except:
            for node in engine.nodes:
                print(self.kernel_code(node))
            raise

    def assert_kernel_audio_multichan(
            self,
            kernel: AudioKernel,
            expected_lines: list[list[str]],
            seconds: float = 1.,
    ):
        try:
            output = np.concat([
                kernel.generate(multi_channel=True)
                for i in range((int(kernel.sample_rate * seconds) + kernel.block_size - 1) // kernel.block_size)
            ], axis=-1)
            output = output[:, :int(seconds * kernel.sample_rate)]
            self.assert_audio_multichan(output, expected_lines)
        except:
            print(kernel._code.code)
            raise

    def assert_audio_equal(
            self,
            expected: Iterable[float],
            audio: Iterable[float],
            decimals: int = 6,
    ):
        if isinstance(expected, np.ndarray):
            expected = self.flat_array(expected)
        if isinstance(audio, np.ndarray):
            audio = self.flat_array(audio)
        expected = np.array(expected, dtype=np.float32)
        audio = np.array(audio, dtype=np.float32)
        self.assertEqual(expected.shape, audio.shape)
        expected = [round(v, decimals) for v in expected.tolist()]
        audio = [round(v, decimals) for v in audio.tolist()]
        if expected != audio:
            raise AssertionError(
                f"Audio not equal\nExpected:\n{expected[:100]}\nGot:\n{audio[:100]}"
            )

    def sample(self, node: AudioNode, pos: int = 0, clip: bool = False) -> np.float32:
        engine = AudioEngine(node)
        try:
            return engine.generate(pos + 1, clip=clip)[0, pos]
        except:
            print(self.kernel_code(node))
            raise

    def assert_sample(self, value: int | float | np.float32, node: AudioNode, pos: int = 0, clip: bool = False):
        self.assertEqual(
            value,
            self.sample(node, pos, clip=clip),
            self.node_code(node)
        )

    def generate(self, node: AudioNode, frames: int):
        try:
            engine = AudioEngine(node)
            return engine.generate(frames)
        except:
            print(self.kernel_code(node))
            raise
