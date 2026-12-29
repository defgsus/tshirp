
from tests.base import *


class TestLogic(TestBase):

    def test_count_valid_parameters(self):
        with self.assertRaises(ValueError, msg="trigger is required"):
            Count()
        with self.assertRaises(TypeError, msg="Expected `start` to be int or AudioNode, got float"):
            Count(trigger=Pulse(1), start=.5)

    def test_count(self):
        node = Count(trigger=OnOff())
        self.assert_audio_equal(
            [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            AudioEngine(node).generate(10, clip=False)
        )
        node = Count(trigger=1-OnOff())
        self.assert_audio_equal(
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5],
            AudioEngine(node).generate(10, clip=False)
        )

    def test_count_start(self):
        node = Count(trigger=OnOff(), start=3)
        self.assert_audio_equal(
            [4, 4, 5, 5, 6, 6, 7, 7, 8, 8],
            AudioEngine(node).generate(10, clip=False)
        )
        node = Count(trigger=1-OnOff(), start=3)
        self.assert_audio_equal(
            [3, 4, 4, 5, 5, 6, 6, 7, 7, 8],
            AudioEngine(node).generate(10, clip=False)
        )

    def test_count_start_node(self):
        node = Count(trigger=OnOff(), start=Sin(0) + 5)
        self.assert_audio_equal(
            [6, 6, 7, 7, 8, 8, 9, 9, 10, 10],
            AudioEngine(node).generate(10, clip=False)
        )

        node = Count(trigger=1-OnOff(), start=Sin(0) + 5)
        self.assert_audio_equal(
            [5, 6, 6, 7, 7, 8, 8, 9, 9, 10],
            AudioEngine(node).generate(10, clip=False)
        )

    def test_sample_and_hold_valid_params(self):
        with self.assertRaises(ValueError, msg="trigger is required"):
            SampleAndHold(Sin(1))

    def test_sample_and_hold(self):
        node = SampleAndHold(Sin(1), Sin(10))
        self.assert_node_audio(node, seconds=2., expected_lines=[
            "........########................................########........................",
            "................................................................................",
            "................................................................................",
            "....####........####........................####........####....................",
            "................................................................................",
            "................................................................................",
            "................................................................................",
            "................................................................................",
            "####................####................####................####................",
            "................................................................................",
            "................................................................................",
            "................................................................................",
            "................................................................................",
            "........................####........####........................####........####",
            "................................................................................",
            "................................................................................",
            "............................########................................########....",
        ])
