import unittest

import numpy as np

from tshirp import *


class TestBase(unittest.TestCase):

    def flat_array(self, audio: AudioArray) -> AudioArray:
        if audio.ndim == 1:
            return audio
        elif audio.ndim == 2:
            if audio.shape[-1] == 1:
                return audio[:, 0]

        raise ValueError(f"Expected audio of shape (N,) or (N, 1), got {audio.shape}")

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

    def assert_audio(self, audio: AudioArray, expected_lines: list[str]):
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

    def assert_node_audio(self, node: AudioNode, expected_lines: list[str], seconds: float = 1.):
        engine = AudioEngine(node)
        output = engine.generate(int(seconds) * engine.sample_rate)
        self.assert_audio(output, expected_lines)

    def sample(self, node: AudioNode, pos: int = 0, clip: bool = False) -> np.float32:
        engine = AudioEngine(node)
        return engine.generate(pos + 1, clip=clip)[pos][0]

    def assert_sample(self, value: int | float | np.float32, node: AudioNode, pos: int = 0, clip: bool = False):
        self.assertEqual(
            value,
            self.sample(node, pos, clip=clip),
            node.gen_code(set())
        )
